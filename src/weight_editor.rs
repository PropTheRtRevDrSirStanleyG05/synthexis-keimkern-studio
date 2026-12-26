//! Weight-Space Editor / Maximizer (Stanley approved 2026-12-25,
//! frontier-gap item 8): an AI editing another AI's trained weights
//! to maximize them, here the 100M recurrent reasoning core
//! ([`crate::reasoning_core`]).
//!
//! ## How it works
//! [`ReasoningCore`] fields are private, so this editor works on the
//! serialized form: parse it into named editable tensors
//! (role / layer / expert) plus per-block ROSA codebooks and
//! Chimera branch scalars, apply edits, re-serialize with CRC, and
//! load the result back through `ReasoningCore::from_bytes` for
//! evaluation. Parse / CRC / shape errors fail closed.
//!
//! Verified layout (read from `reasoning_core.rs`, not assumed):
//! magic `KEIMRC2\0` (current) or `KEIMRC1\0` (legacy, loads with
//! default ROSA/scalars), 11 little-endian u64s (10 config fields
//! in `ReasoningConfig` declaration order, then `trained_steps`),
//! then matrices in this exact order: `bridge`, `bridge_proj`,
//! `readout`, then per block `state_matrix`, `liv`, `ttt`,
//! `sulora_router`, `gated_delta`, `titans_w1`, `titans_w2`, `rma`,
//! `jepa_w1`, `jepa_w2`, then that block's expert triples (`gate`,
//! `up`, `down` per expert). Each matrix is rows u64, cols u64,
//! scale f32, `rows*cols` i8 ternary codes, then `res_u`
//! (`rows*rank` f32) and `res_v` (`rank*cols` f32), rank =
//! `config.residual_rank`. KEIMRC2 then appends, per block, the
//! 4096-f32 ROSA codebook and the 15 branch scalars
//! (`ChimeraBlockScalars::NAMES` order). A CRC-32
//! (`crate::session_state::crc32`) over all preceding bytes trails
//! the file. `to_bytes` always writes KEIMRC2; a KEIMRC1 base
//! therefore migrates on first edit (rollback still returns the
//! original v1 bytes byte-exact).
//!
//! ## Chimera branch coverage (2026-12-25 follow-up)
//! Every reasoning-core Chimera memory branch is editable and
//! named in [`branch_registry`]: State Matrix, LIV (+ decay
//! scalar), TTT-E2E (+ inner-loop eta), SuLoRA router/experts
//! (+ gain/tilt scalars), ROSA codebook (in this core a stored
//! codebook bias, not the main stack's suffix history), Gated
//! DeltaNet (+ decay), Titans MAL MLP (+ surprise/forgetting/eta/
//! alpha/theta gate scalars), RMA slots (+ gain), JEPA
//! encoder/predictor (+ gains). Per-branch edit sessions
//! ([`run_branch_sessions`]) restrict the search to one branch at
//! a time and report gain / edit norm / committed-or-rolled-back
//! per branch. Memory-specific verified objectives
//! ([`memory_task_set`]: associative recall, delayed recall vs
//! forgetting, multi-hop chain, contradiction/update, cross-tier
//! ChimeraState trace fidelity) are deterministic latent proxy
//! tasks with a held-out split — never benchmark suites.
//!
//! Scope honesty: the registry/search above covers the reasoning
//! core's Chimera branches. The main Chimera Layers are separate
//! weights. Clean adapters exist for part of them and are
//! provided: [`edit_titans_memory`] (main-stack `titans.rs`
//! associative memory: outer params + online memory block +
//! present-write programming, gated with exact rollback) and
//! [`scale_tier_weights`] (`chimera_state::TierWeights`: Tier 1
//! dense Titans w1/w2, stored Titans residual/outer, RMA params,
//! JEPA online predictor). Precise remainder: main-stack State
//! Matrix / LIV / TTT-E2E / SuLoRA / ROSA / Gated DeltaNet weights
//! live inside `KeimModel`/trainer seeded params with no flat
//! public accessor (only Titans/RMA/JEPA have
//! `*_weights`/`apply_*` accessors in `keimkern.rs`), and the
//! Titans gate-network layout inside `outer_params` is private, so
//! gate edits there are whole-outer scaling, not per-gate-bias
//! edits. Those need a `keimkern.rs` accessor, out of this
//! module's file ownership.
//!
//! ## Operators
//! Per-role / per-layer / per-expert / per-tensor scaling (matrix
//! scale + residual, so the whole effective matrix scales, or
//! residual-only), low-rank delta edits (replace the weakest
//! residual component, or fold into ternary codes by
//! requantization), SuLoRA router/expert edits (per-expert router
//! logit tilt; note a uniform positive router scale cannot change
//! top-k ranking, so tilt is the meaningful router operator),
//! ternary threshold tuning (requantization-threshold proxy, see
//! below) and scale retuning, pruning/sparsification (smallest
//! residual entries and lowest-importance codes), adapter /
//! task-vector arithmetic between two snapshots (add / subtract /
//! interpolate), and activation-guided importance (channel
//! magnitudes from `embed`/`reason` on probe tasks, plus an
//! objective-sensitivity scan per role).
//!
//! ## Search
//! A diagonal CMA-ES-style black-box search (sep-CMA-like: per-
//! dimension variance adaptation, **not** full-covariance CMA-ES)
//! over a bounded edit-parameter vector (per-role log-scales,
//! residual scale, router tilt, readout low-rank magnitude, and —
//! only when explicitly enabled, since they scan codes — pruning
//! and ternary-flip rates), with a deterministic seed, population /
//! generation / evaluation / time budgets, an analytic optimal
//! readout-scale seed candidate (closed form for latent MSE, since
//! scaling readout scale + residual scales the whole readout), and
//! a finite-difference coordinate polish on the scale parameters
//! (labelled honestly: finite differences through `reason()`, not
//! analytic backprop — the core exposes no internal gradients).
//!
//! The objective is **only** caller-supplied verified held-out
//! curriculum/canary tasks (latent-target MSE and/or numeric error
//! through `reason()`), penalized by a latency estimate (nonzero
//! code fraction — the core's matvec skips zero codes), an
//! edit-norm term, and a resident-bytes-unchanged check. It never
//! touches benchmark suites (Stanley protocol: no benchmarking
//! before he says so; preset defaults to Off).
//!
//! ## Integrity
//! Every session snapshots the base bytes first (own
//! [`SnapshotManifest`]: length + CRC-32 + FNV-1a-64 hash + tensor
//! inventory; `chimera_state` has no clean Lock-Skill API for core
//! weight bytes, so this module keeps its own snapshot struct). The
//! edited core is committed only if the canary objective improves
//! and the regression set does not degrade beyond tolerance;
//! otherwise the session returns the original bytes byte-exact
//! (rollback, proven in tests). Every step is recorded in a proof
//! trace (operator, target, magnitude, objective before/after,
//! seed, budget). Edited deltas export/import in a CRC-protected
//! sparse format that fails closed and can require an exact base
//! hash match.
//!
//! ## Honest bounds
//! This optimizes existing weights against supplied verified tasks;
//! it creates no frontier knowledge and can overfit the search set
//! (the separate canary/regression gate mitigates, not eliminates,
//! that). Gains are measured numbers on those tasks only, never
//! benchmark claims. Ternary "threshold" tuning is a proxy: the
//! pre-quantization weights are not stored, so flips are chosen by
//! requantizing the effective weight (ternary + low-rank residual)
//! against the half-scale threshold. Activation importance is a
//! proxy too: only anchor/embed/output channel magnitudes are
//! observable through the public API, not internal activations.
//! Low-rank deltas cannot raise the stored residual rank: they
//! replace the weakest existing component (its norm is reported)
//! or fold into codes with requantization error. Memory: a session
//! transiently holds the base tensors, the working tensors, the
//! serialized candidate, and one loaded core — roughly 3-4x the
//! serialized size; code-scanning operators are opt-in for that
//! reason and evaluation count is the caller's budget lever on the
//! full-size core.

use crate::chimera_state::{project_down, project_up, ChimeraState, Tier, TierWeights};
use crate::reasoning_core::{
    ChimeraBlockScalars, ReasoningConfig, ReasoningCore, ReasoningPreset, ROSA_CODEBOOK_LEN,
    ROSA_DEFAULT_VALUE,
};
use crate::titans::TitansMemory;
use std::time::Instant;

// ------------------------------------------------------------------
// Roles and editable tensors
// ------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorRole {
    Bridge,
    BridgeProj,
    Readout,
    StateMatrix,
    Liv,
    Ttt,
    SuloraRouter,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    GatedDelta,
    TitansW1,
    TitansW2,
    Rma,
    JepaW1,
    JepaW2,
}
impl TensorRole {
    pub fn label(self) -> &'static str {
        match self {
            TensorRole::Bridge => "bridge",
            TensorRole::BridgeProj => "bridge_proj",
            TensorRole::Readout => "readout",
            TensorRole::StateMatrix => "state_matrix",
            TensorRole::Liv => "liv",
            TensorRole::Ttt => "ttt",
            TensorRole::SuloraRouter => "sulora_router",
            TensorRole::ExpertGate => "expert_gate",
            TensorRole::ExpertUp => "expert_up",
            TensorRole::ExpertDown => "expert_down",
            TensorRole::GatedDelta => "gated_delta",
            TensorRole::TitansW1 => "titans_w1",
            TensorRole::TitansW2 => "titans_w2",
            TensorRole::Rma => "rma",
            TensorRole::JepaW1 => "jepa_w1",
            TensorRole::JepaW2 => "jepa_w2",
        }
    }
    pub fn all() -> [TensorRole; 16] {
        [
            TensorRole::Bridge,
            TensorRole::BridgeProj,
            TensorRole::Readout,
            TensorRole::StateMatrix,
            TensorRole::Liv,
            TensorRole::Ttt,
            TensorRole::SuloraRouter,
            TensorRole::ExpertGate,
            TensorRole::ExpertUp,
            TensorRole::ExpertDown,
            TensorRole::GatedDelta,
            TensorRole::TitansW1,
            TensorRole::TitansW2,
            TensorRole::Rma,
            TensorRole::JepaW1,
            TensorRole::JepaW2,
        ]
    }
    fn code(self) -> u8 {
        TensorRole::all().iter().position(|r| *r == self).unwrap() as u8
    }
    fn from_code(c: u8) -> Option<Self> {
        TensorRole::all().get(c as usize).copied()
    }
    fn is_expert(self) -> bool {
        matches!(
            self,
            TensorRole::ExpertGate | TensorRole::ExpertUp | TensorRole::ExpertDown
        )
    }
}

// ------------------------------------------------------------------
// Chimera branch registry: every memory branch, named and editable
// ------------------------------------------------------------------

/// One Chimera memory branch of the reasoning core. Bridge /
/// bridge-proj / readout are not memory branches and are edited
/// through the full-session parameters, not branch sessions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChimeraBranch {
    StateMatrix,
    Liv,
    TttE2e,
    SuLora,
    Rosa,
    GatedDeltaNet,
    Titans,
    Rma,
    Jepa,
}
impl ChimeraBranch {
    pub fn all() -> [ChimeraBranch; 9] {
        [
            ChimeraBranch::StateMatrix,
            ChimeraBranch::Liv,
            ChimeraBranch::TttE2e,
            ChimeraBranch::SuLora,
            ChimeraBranch::Rosa,
            ChimeraBranch::GatedDeltaNet,
            ChimeraBranch::Titans,
            ChimeraBranch::Rma,
            ChimeraBranch::Jepa,
        ]
    }
    pub fn label(self) -> &'static str {
        match self {
            ChimeraBranch::StateMatrix => "state_matrix",
            ChimeraBranch::Liv => "liv",
            ChimeraBranch::TttE2e => "ttt_e2e",
            ChimeraBranch::SuLora => "sulora",
            ChimeraBranch::Rosa => "rosa",
            ChimeraBranch::GatedDeltaNet => "gated_delta_net",
            ChimeraBranch::Titans => "titans",
            ChimeraBranch::Rma => "rma",
            ChimeraBranch::Jepa => "jepa",
        }
    }
    pub fn from_label(s: &str) -> Option<Self> {
        ChimeraBranch::all()
            .into_iter()
            .find(|b| b.label() == s.trim().to_ascii_lowercase())
    }
    /// Tensor roles belonging to this branch (empty for ROSA, whose
    /// weights are the codebook).
    pub fn roles(self) -> &'static [TensorRole] {
        match self {
            ChimeraBranch::StateMatrix => &[TensorRole::StateMatrix],
            ChimeraBranch::Liv => &[TensorRole::Liv],
            ChimeraBranch::TttE2e => &[TensorRole::Ttt],
            ChimeraBranch::SuLora => &[
                TensorRole::SuloraRouter,
                TensorRole::ExpertGate,
                TensorRole::ExpertUp,
                TensorRole::ExpertDown,
            ],
            ChimeraBranch::Rosa => &[],
            ChimeraBranch::GatedDeltaNet => &[TensorRole::GatedDelta],
            ChimeraBranch::Titans => &[TensorRole::TitansW1, TensorRole::TitansW2],
            ChimeraBranch::Rma => &[TensorRole::Rma],
            ChimeraBranch::Jepa => &[TensorRole::JepaW1, TensorRole::JepaW2],
        }
    }
    /// Per-block scalar params belonging to this branch.
    pub fn scalar_names(self) -> &'static [&'static str] {
        match self {
            ChimeraBranch::StateMatrix => &["state_gain"],
            ChimeraBranch::Liv => &["liv_decay"],
            ChimeraBranch::TttE2e => &["ttt_eta"],
            ChimeraBranch::SuLora => &["sulora_gain", "router_tilt"],
            ChimeraBranch::Rosa => &["rosa_gain"],
            ChimeraBranch::GatedDeltaNet => &["gated_delta_decay"],
            ChimeraBranch::Titans => &[
                "titans_surprise",
                "titans_forgetting",
                "titans_eta",
                "titans_alpha",
                "titans_theta",
            ],
            ChimeraBranch::Rma => &["rma_gain"],
            ChimeraBranch::Jepa => &["jepa_gain", "jepa_energy_gain"],
        }
    }
    pub fn has_codebook(self) -> bool {
        matches!(self, ChimeraBranch::Rosa)
    }
}

#[derive(Clone, Debug)]
pub struct BranchRegistryEntry {
    pub branch: ChimeraBranch,
    pub tensor_count: usize,
    pub tensor_codes: usize,
    pub residual_entries: usize,
    pub codebook_entries: usize,
    pub scalar_names: Vec<&'static str>,
    pub scalar_params: usize,
    /// Stored editable values: codes + residual entries + codebook
    /// entries + scalar params, across all blocks.
    pub editable_values: usize,
}
impl BranchRegistryEntry {
    pub fn status_line(&self) -> String {
        format!(
            "branch {:<16} tensors={:<4} codes={:<9} residual-entries={:<7} codebook-entries={:<6} scalars={} ({}) editable-values={}",
            self.branch.label(),
            self.tensor_count,
            self.tensor_codes,
            self.residual_entries,
            self.codebook_entries,
            self.scalar_params,
            self.scalar_names.join(","),
            self.editable_values
        )
    }
}

/// Registry of every Chimera memory branch with its editable
/// tensors / codebook / scalars counted from a parsed core.
pub fn branch_registry(core: &EditableCore) -> Vec<BranchRegistryEntry> {
    ChimeraBranch::all()
        .into_iter()
        .map(|branch| {
            let tensors: Vec<&EditableTensor> = core
                .tensors
                .iter()
                .filter(|t| branch.roles().contains(&t.role))
                .collect();
            let tensor_codes: usize = tensors.iter().map(|t| t.codes.len()).sum();
            let residual_entries: usize = tensors
                .iter()
                .map(|t| t.res_u.len() + t.res_v.len())
                .sum();
            let codebook_entries = if branch.has_codebook() {
                core.rosa.iter().map(|c| c.len()).sum()
            } else {
                0
            };
            let scalar_params = branch.scalar_names().len() * core.scalars.len();
            BranchRegistryEntry {
                branch,
                tensor_count: tensors.len(),
                tensor_codes,
                residual_entries,
                codebook_entries,
                scalar_names: branch.scalar_names().to_vec(),
                scalar_params,
                editable_values: tensor_codes
                    + residual_entries
                    + codebook_entries
                    + scalar_params,
            }
        })
        .collect()
}

/// Branch registry lines for a serialized core (panel/report use).
pub fn branch_registry_lines(core_bytes: &[u8]) -> Result<Vec<String>, String> {
    let core = EditableCore::parse(core_bytes)?;
    let mut lines = vec![format!(
        "Chimera branch registry (KEIMRC{} input, {} blocks): every memory branch editable",
        core.source_version, core.config.blocks
    )];
    for entry in branch_registry(&core) {
        lines.push(entry.status_line());
    }
    lines.push(
        "scope: reasoning-core Chimera branches; main-stack Titans/RMA/JEPA via TierWeights/TitansMemory adapters, other main-stack branch weights have no flat accessor (see module docs)"
            .to_string(),
    );
    Ok(lines)
}

#[derive(Clone, Debug)]
pub struct EditableTensor {
    pub name: String,
    pub role: TensorRole,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub codes: Vec<i8>,
    pub res_u: Vec<f32>, // rows x rank
    pub res_v: Vec<f32>, // rank x cols
    pub rank: usize,
}
impl EditableTensor {
    pub fn nonzero_codes(&self) -> usize {
        self.codes.iter().filter(|c| **c != 0).count()
    }
    pub fn code_sparsity(&self) -> f32 {
        if self.codes.is_empty() {
            0.0
        } else {
            1.0 - self.nonzero_codes() as f32 / self.codes.len() as f32
        }
    }
    pub fn residual_norm(&self) -> f32 {
        self.res_u
            .iter()
            .chain(&self.res_v)
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt()
    }
    /// Exact residual entry `(U V)[r][c]`.
    pub fn residual_entry(&self, r: usize, c: usize) -> f32 {
        (0..self.rank)
            .map(|k| self.res_u[r * self.rank + k] * self.res_v[k * self.cols + c])
            .sum()
    }
    /// Effective weight entry: ternary part + residual part.
    pub fn effective_entry(&self, r: usize, c: usize) -> f32 {
        self.codes[r * self.cols + c] as f32 * self.scale + self.residual_entry(r, c)
    }
    /// `||U V||_F^2` via Gram matrices, exact at every rank
    /// (stored rank is 4 at full size, capped at 64 on parse).
    fn residual_frobenius_sq(&self) -> f32 {
        gram_frobenius_sq(&self.res_u, &self.res_v, self.rows, self.cols, self.rank)
    }
    /// Approximate `||W_eff||_F^2`: ternary and residual parts summed
    /// (their cross term is ignored; documented estimate).
    pub fn frobenius_sq(&self) -> f32 {
        self.nonzero_codes() as f32 * self.scale * self.scale + self.residual_frobenius_sq()
    }
    /// Scale the whole effective matrix by `factor` (ternary scale
    /// and residual factor together).
    pub fn scale_total(&mut self, factor: f32) {
        self.scale *= factor;
        for v in self.res_u.iter_mut() {
            *v *= factor;
        }
    }
    /// Scale only the low-rank residual product.
    pub fn scale_residual(&mut self, factor: f32) {
        for v in self.res_u.iter_mut() {
            *v *= factor;
        }
    }
    /// Add `coeff * u v^T` by replacing the weakest residual
    /// component (smallest `||U[:,k]|| * ||V[k,:]||`). Returns the
    /// norm of the component that was sacrificed. `u`/`v` need not
    /// be unit; the delta Frobenius norm is
    /// `|coeff| * ||u|| * ||v||`.
    pub fn add_low_rank_replace(
        &mut self,
        u: &[f32],
        v: &[f32],
        coeff: f32,
    ) -> Result<f32, String> {
        if u.len() != self.rows || v.len() != self.cols {
            return Err(format!(
                "weight editor: low-rank delta shape {}x{} != tensor {} {}x{}",
                u.len(),
                v.len(),
                self.name,
                self.rows,
                self.cols
            ));
        }
        if self.rank == 0 {
            return Err("weight editor: tensor has residual rank 0".into());
        }
        if !coeff.is_finite() || u.iter().chain(v).any(|x| !x.is_finite()) {
            return Err("weight editor: non-finite low-rank delta".into());
        }
        let mut weakest = 0usize;
        let mut weakest_norm = f32::INFINITY;
        for k in 0..self.rank {
            let un: f32 = (0..self.rows)
                .map(|r| self.res_u[r * self.rank + k].powi(2))
                .sum::<f32>()
                .sqrt();
            let vn: f32 = self.res_v[k * self.cols..(k + 1) * self.cols]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            if un * vn < weakest_norm {
                weakest_norm = un * vn;
                weakest = k;
            }
        }
        for r in 0..self.rows {
            self.res_u[r * self.rank + weakest] = coeff * u[r];
        }
        self.res_v[weakest * self.cols..(weakest + 1) * self.cols].copy_from_slice(v);
        Ok(weakest_norm)
    }
    /// Fold the residual into the ternary codes by requantizing the
    /// effective weight at the current scale, then zero the
    /// residual. Returns (codes changed, max requantization error).
    /// Scans every entry: O(rows*cols*rank).
    pub fn fold_residual_into_codes(&mut self) -> (usize, f32) {
        let mut changed = 0usize;
        let mut max_err = 0.0f32;
        let scale = if self.scale.abs() > 1e-12 {
            self.scale
        } else {
            1e-12
        };
        for r in 0..self.rows {
            for c in 0..self.cols {
                let idx = r * self.cols + c;
                let eff = self.codes[idx] as f32 * self.scale + self.residual_entry(r, c);
                let q = (eff / scale).round().clamp(-1.0, 1.0) as i8;
                if q != self.codes[idx] {
                    changed += 1;
                    self.codes[idx] = q;
                }
                max_err = max_err.max((eff - q as f32 * self.scale).abs());
            }
        }
        for v in self.res_u.iter_mut().chain(self.res_v.iter_mut()) {
            *v = 0.0;
        }
        (changed, max_err)
    }
}

fn gram_frobenius_sq(u: &[f32], v: &[f32], rows: usize, cols: usize, rank: usize) -> f32 {
    if rank == 0 || rows == 0 || cols == 0 {
        return 0.0;
    }
    // Exact at every rank: ||U V||_F^2 = trace((U^T U)(V V^T)).
    // (The old rank>16 `||U||_F^2 ||V||_F^2` fallback was only an
    // upper bound.) f64 accumulation keeps the Gram sums accurate
    // when components nearly cancel. Cost O((rows+cols)*rank^2);
    // rank is capped at 64 on parse, 4 at full size.
    let mut gu = vec![0.0f64; rank * rank];
    for r in 0..rows {
        for a in 0..rank {
            for b in 0..rank {
                gu[a * rank + b] += u[r * rank + a] as f64 * u[r * rank + b] as f64;
            }
        }
    }
    let mut gv = vec![0.0f64; rank * rank];
    for a in 0..rank {
        for b in 0..rank {
            gv[a * rank + b] = v[a * cols..(a + 1) * cols]
                .iter()
                .zip(&v[b * cols..(b + 1) * cols])
                .map(|(x, y)| *x as f64 * *y as f64)
                .sum();
        }
    }
    let total: f64 = (0..rank)
        .map(|a| {
            (0..rank)
                .map(|b| gu[a * rank + b] * gv[b * rank + a])
                .sum::<f64>()
        })
        .sum();
    total.max(0.0) as f32
}

/// `||U V - U0 V0||_F^2` via Gram matrices, exact at every rank:
/// `||UV||^2 + ||U0V0||^2 - 2*trace((U^T U0)(V0 V^T))`, with the
/// cross term computed in f64. (The old rank>16 fallback,
/// `(||U,V|| - ||U0,V0||)^2` over concatenated factor norms, was
/// NOT conservative: a sign flip `U -> -U` has identical factor
/// norms, so it measured a `2||UV||` edit as zero and let it pass
/// the `max_delta_norm` budget gate unmeasured.)
fn residual_delta_sq(a: &EditableTensor, b: &EditableTensor) -> f32 {
    let rank = a.rank;
    if rank == 0 {
        return 0.0;
    }
    let cross: f64 = {
        // trace((U^T U0)(V0 V^T))
        let mut gu = vec![0.0f64; rank * rank];
        for r in 0..a.rows {
            for x in 0..rank {
                for y in 0..rank {
                    gu[x * rank + y] +=
                        a.res_u[r * rank + x] as f64 * b.res_u[r * rank + y] as f64;
                }
            }
        }
        let mut gv = vec![0.0f64; rank * rank];
        for x in 0..rank {
            for y in 0..rank {
                gv[x * rank + y] = b.res_v[x * a.cols..(x + 1) * a.cols]
                    .iter()
                    .zip(&a.res_v[y * a.cols..(y + 1) * a.cols])
                    .map(|(p, q)| *p as f64 * *q as f64)
                    .sum();
            }
        }
        (0..rank)
            .map(|x| {
                (0..rank)
                    .map(|y| gu[x * rank + y] * gv[y * rank + x])
                    .sum::<f64>()
            })
            .sum()
    };
    (a.residual_frobenius_sq() as f64 + b.residual_frobenius_sq() as f64 - 2.0 * cross)
        .max(0.0) as f32
}

// ------------------------------------------------------------------
// Editable core: parse / serialize KEIMRC1
// ------------------------------------------------------------------

#[derive(Clone)]
pub struct EditableCore {
    pub config: ReasoningConfig,
    pub trained_steps: usize,
    pub tensors: Vec<EditableTensor>,
    /// Per-block ROSA codebooks (4096 f32 each).
    pub rosa: Vec<Vec<f32>>,
    /// Per-block Chimera branch scalars.
    pub scalars: Vec<ChimeraBlockScalars>,
    /// Format version the core was parsed from (1 or 2).
    pub source_version: u8,
}

fn expected_shapes(
    cfg: &ReasoningConfig,
) -> Vec<(
    String,
    TensorRole,
    Option<usize>,
    Option<usize>,
    usize,
    usize,
)> {
    let d = cfg.dim;
    let mut out = vec![
        (
            "bridge".to_string(),
            TensorRole::Bridge,
            None,
            None,
            cfg.bridge_vocab,
            d,
        ),
        (
            "bridge_proj".to_string(),
            TensorRole::BridgeProj,
            None,
            None,
            d,
            d,
        ),
        ("readout".to_string(), TensorRole::Readout, None, None, d, d),
    ];
    for l in 0..cfg.blocks {
        let block_mats: [(&str, TensorRole, usize, usize); 10] = [
            ("state_matrix", TensorRole::StateMatrix, d, d),
            ("liv", TensorRole::Liv, d, d),
            ("ttt", TensorRole::Ttt, d, d),
            ("sulora_router", TensorRole::SuloraRouter, cfg.experts, d),
            ("gated_delta", TensorRole::GatedDelta, d, d),
            ("titans_w1", TensorRole::TitansW1, 2 * cfg.titans_hidden, d),
            ("titans_w2", TensorRole::TitansW2, d, cfg.titans_hidden),
            ("rma", TensorRole::Rma, cfg.rma_width, d),
            ("jepa_w1", TensorRole::JepaW1, cfg.jepa_hidden, d),
            ("jepa_w2", TensorRole::JepaW2, d, cfg.jepa_hidden),
        ];
        for (name, role, rows, cols) in block_mats {
            out.push((format!("block{l}.{name}"), role, Some(l), None, rows, cols));
        }
        for e in 0..cfg.experts {
            out.push((
                format!("block{l}.expert{e}.gate"),
                TensorRole::ExpertGate,
                Some(l),
                Some(e),
                cfg.expert_hidden,
                d,
            ));
            out.push((
                format!("block{l}.expert{e}.up"),
                TensorRole::ExpertUp,
                Some(l),
                Some(e),
                cfg.expert_hidden,
                d,
            ));
            out.push((
                format!("block{l}.expert{e}.down"),
                TensorRole::ExpertDown,
                Some(l),
                Some(e),
                d,
                cfg.expert_hidden,
            ));
        }
    }
    out
}

fn config_fields(cfg: &ReasoningConfig) -> [usize; 10] {
    [
        cfg.dim,
        cfg.blocks,
        cfg.experts,
        cfg.top_k,
        cfg.expert_hidden,
        cfg.jepa_hidden,
        cfg.titans_hidden,
        cfg.rma_width,
        cfg.bridge_vocab,
        cfg.residual_rank,
    ]
}

fn validate_config(cfg: &ReasoningConfig) -> Result<(), String> {
    let bad = |what: &str| Err(format!("weight editor: config {what} out of bounds"));
    if cfg.dim == 0 || cfg.dim > 4096 {
        return bad("dim");
    }
    if cfg.blocks > 64 {
        return bad("blocks");
    }
    if cfg.experts == 0 || cfg.experts > 256 {
        return bad("experts");
    }
    if cfg.top_k == 0 || cfg.top_k > cfg.experts {
        return bad("top_k");
    }
    if cfg.expert_hidden == 0 || cfg.expert_hidden > 8192 {
        return bad("expert_hidden");
    }
    if cfg.jepa_hidden == 0 || cfg.jepa_hidden > 16384 {
        return bad("jepa_hidden");
    }
    if cfg.titans_hidden == 0 || cfg.titans_hidden > 8192 {
        return bad("titans_hidden");
    }
    if cfg.rma_width == 0 || cfg.rma_width > 8192 {
        return bad("rma_width");
    }
    if cfg.bridge_vocab == 0 || cfg.bridge_vocab > (1 << 20) {
        return bad("bridge_vocab");
    }
    if cfg.residual_rank > 64 {
        return bad("residual_rank");
    }
    Ok(())
}

impl EditableCore {
    /// Parse `KEIMRC2` (or legacy `KEIMRC1`, ROSA/scalars at
    /// defaults) bytes into editable tensors + codebooks + scalars.
    /// Fail closed on magic / CRC / config / shape / code /
    /// finiteness errors. The expected total length is computed
    /// from the config before any large allocation, so a hostile
    /// header cannot force a huge allocation.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 11 * 8 + 4
            || (&bytes[..8] != b"KEIMRC1\0" && &bytes[..8] != b"KEIMRC2\0")
        {
            return Err("weight editor: bad KEIMRC magic".into());
        }
        let source_version = if &bytes[..8] == b"KEIMRC2\0" { 2 } else { 1 };
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        let stored = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crate::session_state::crc32(body) != stored {
            return Err("weight editor: CRC mismatch (fail closed)".into());
        }
        let mut pos = 8usize;
        let read_u64 = |pos: &mut usize| -> Result<usize, String> {
            let v = body.get(*pos..*pos + 8).ok_or("weight editor: truncated")?;
            *pos += 8;
            usize::try_from(u64::from_le_bytes(v.try_into().unwrap()))
                .map_err(|_| "weight editor: integer overflow".to_string())
        };
        let config = ReasoningConfig {
            dim: read_u64(&mut pos)?,
            blocks: read_u64(&mut pos)?,
            experts: read_u64(&mut pos)?,
            top_k: read_u64(&mut pos)?,
            expert_hidden: read_u64(&mut pos)?,
            jepa_hidden: read_u64(&mut pos)?,
            titans_hidden: read_u64(&mut pos)?,
            rma_width: read_u64(&mut pos)?,
            bridge_vocab: read_u64(&mut pos)?,
            residual_rank: read_u64(&mut pos)?,
        };
        validate_config(&config)?;
        let trained_steps = read_u64(&mut pos)?;
        let shapes = expected_shapes(&config);
        let rank = config.residual_rank;
        // Expected body length, checked arithmetic, before allocating.
        let mut expected = pos;
        for (_, _, _, _, rows, cols) in &shapes {
            let codes = rows
                .checked_mul(*cols)
                .ok_or("weight editor: size overflow")?;
            let res = (rows + cols)
                .checked_mul(rank)
                .and_then(|n| n.checked_mul(4))
                .ok_or("weight editor: size overflow")?;
            expected = expected
                .checked_add(8 + 8 + 4)
                .and_then(|n| n.checked_add(codes))
                .and_then(|n| n.checked_add(res))
                .ok_or("weight editor: size overflow")?;
        }
        if source_version >= 2 {
            let section = config
                .blocks
                .checked_mul(ROSA_CODEBOOK_LEN + ChimeraBlockScalars::COUNT)
                .and_then(|n| n.checked_mul(4))
                .ok_or("weight editor: size overflow")?;
            expected = expected
                .checked_add(section)
                .ok_or("weight editor: size overflow")?;
        }
        if expected != body.len() {
            return Err(format!(
                "weight editor: length mismatch (expected {expected} body bytes, got {})",
                body.len()
            ));
        }
        let mut tensors = Vec::with_capacity(shapes.len());
        for (name, role, layer, expert, rows, cols) in shapes {
            let r = read_u64(&mut pos)?;
            let c = read_u64(&mut pos)?;
            if r != rows || c != cols {
                return Err(format!(
                    "weight editor: tensor {name} shape {r}x{c} != expected {rows}x{cols}"
                ));
            }
            let scale = f32::from_le_bytes(
                body.get(pos..pos + 4)
                    .ok_or("weight editor: truncated")?
                    .try_into()
                    .unwrap(),
            );
            pos += 4;
            if !scale.is_finite() {
                return Err(format!("weight editor: tensor {name} non-finite scale"));
            }
            let n = rows * cols;
            let code_bytes = body.get(pos..pos + n).ok_or("weight editor: truncated")?;
            let mut codes = Vec::with_capacity(n);
            for b in code_bytes {
                let code = *b as i8;
                if !(-1..=1).contains(&code) {
                    return Err(format!("weight editor: tensor {name} non-ternary code"));
                }
                codes.push(code);
            }
            pos += n;
            let read_res = |pos: &mut usize, count: usize| -> Result<Vec<f32>, String> {
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    let v = f32::from_le_bytes(
                        body.get(*pos..*pos + 4)
                            .ok_or("weight editor: truncated")?
                            .try_into()
                            .unwrap(),
                    );
                    *pos += 4;
                    if !v.is_finite() {
                        return Err(format!("weight editor: tensor {name} non-finite residual"));
                    }
                    out.push(v);
                }
                Ok(out)
            };
            let res_u = read_res(&mut pos, rows * rank)?;
            let res_v = read_res(&mut pos, rank * cols)?;
            tensors.push(EditableTensor {
                name,
                role,
                layer,
                expert,
                rows,
                cols,
                scale,
                codes,
                res_u,
                res_v,
                rank,
            });
        }
        let mut rosa: Vec<Vec<f32>> = (0..config.blocks)
            .map(|_| vec![ROSA_DEFAULT_VALUE; ROSA_CODEBOOK_LEN])
            .collect();
        let mut scalars = vec![ChimeraBlockScalars::default(); config.blocks];
        if source_version >= 2 {
            for block in 0..config.blocks {
                for v in rosa[block].iter_mut() {
                    *v = f32::from_le_bytes(
                        body.get(pos..pos + 4)
                            .ok_or("weight editor: truncated ROSA codebook")?
                            .try_into()
                            .unwrap(),
                    );
                    pos += 4;
                    if !v.is_finite() {
                        return Err("weight editor: non-finite ROSA codebook entry".into());
                    }
                }
                let mut arr = [0.0f32; ChimeraBlockScalars::COUNT];
                for v in arr.iter_mut() {
                    *v = f32::from_le_bytes(
                        body.get(pos..pos + 4)
                            .ok_or("weight editor: truncated branch scalars")?
                            .try_into()
                            .unwrap(),
                    );
                    pos += 4;
                }
                scalars[block] = ChimeraBlockScalars::from_array(arr);
                scalars[block]
                    .validate()
                    .map_err(|e| format!("weight editor: block{block} {e}"))?;
            }
        }
        if pos != body.len() {
            return Err("weight editor: trailing bytes".into());
        }
        Ok(EditableCore {
            config,
            trained_steps,
            tensors,
            rosa,
            scalars,
            source_version,
        })
    }

    /// Serialize to `KEIMRC2` with CRC (ROSA codebooks + branch
    /// scalars included). Unedited round-trip of a v2 core is
    /// byte-exact (f32 bit patterns and codes are preserved); a v1
    /// core migrates to v2.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_bytes_version(2)
    }
    /// Legacy KEIMRC1 serialization (lossy: drops ROSA/scalars).
    pub fn to_bytes_v1(&self) -> Vec<u8> {
        self.to_bytes_version(1)
    }
    fn to_bytes_version(&self, version: u8) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(if version >= 2 { b"KEIMRC2\0" } else { b"KEIMRC1\0" });
        for v in config_fields(&self.config) {
            out.extend_from_slice(&(v as u64).to_le_bytes());
        }
        out.extend_from_slice(&(self.trained_steps as u64).to_le_bytes());
        for t in &self.tensors {
            out.extend_from_slice(&(t.rows as u64).to_le_bytes());
            out.extend_from_slice(&(t.cols as u64).to_le_bytes());
            out.extend_from_slice(&t.scale.to_le_bytes());
            out.extend(t.codes.iter().map(|c| *c as u8));
            for v in t.res_u.iter().chain(&t.res_v) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if version >= 2 {
            for block in 0..self.config.blocks {
                if let Some(codebook) = self.rosa.get(block) {
                    for v in codebook {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let scalars = self
                    .scalars
                    .get(block)
                    .copied()
                    .unwrap_or_default();
                for v in scalars.to_array() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let crc = crate::session_state::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn tensor(&self, name: &str) -> Option<&EditableTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn tensor_mut(&mut self, name: &str) -> Option<&mut EditableTensor> {
        self.tensors.iter_mut().find(|t| t.name == name)
    }
    pub fn total_codes(&self) -> usize {
        self.tensors.iter().map(|t| t.codes.len()).sum()
    }
    pub fn nonzero_codes(&self) -> usize {
        self.tensors.iter().map(|t| t.nonzero_codes()).sum()
    }
    /// Nonzero code fraction: the latency estimate (the core matvec
    /// skips zero codes).
    pub fn nonzero_fraction(&self) -> f32 {
        let total = self.total_codes();
        if total == 0 {
            0.0
        } else {
            self.nonzero_codes() as f32 / total as f32
        }
    }
    /// Matches `ReasoningCore::resident_bytes` (stored i8 codes +
    /// ROSA codebooks + branch scalars as f32; low-rank residuals
    /// are resident but uncounted in both, documented there).
    pub fn resident_bytes(&self) -> usize {
        self.total_codes()
            + self.rosa.iter().map(|c| c.len() * 4).sum::<usize>()
            + self.scalars.len() * ChimeraBlockScalars::COUNT * 4
    }
    pub fn frobenius_norm(&self) -> f32 {
        let tensors: f32 = self.tensors.iter().map(|t| t.frobenius_sq()).sum();
        let rosa: f32 = self
            .rosa
            .iter()
            .flat_map(|c| c.iter())
            .map(|v| v * v)
            .sum();
        (tensors + rosa).sqrt()
    }
    /// Estimated Frobenius norm of the edit from `base` to `self`
    /// (ternary + residual parts; cross term ignored). Scans codes
    /// only for tensors whose codes actually changed is not tracked,
    /// so this scans codes when scales differ per-entry... in
    /// practice: if a tensor's scale changed but codes are compared
    /// entrywise only when `scan_codes` is set; otherwise the
    /// ternary term uses the base nonzero count.
    pub fn edit_norm_from(&self, base: &EditableCore, scan_codes: bool) -> f32 {
        let mut acc = 0.0f32;
        for (t, b) in self.tensors.iter().zip(&base.tensors) {
            if scan_codes {
                let mut s = 0.0f32;
                for (nc, oc) in t.codes.iter().zip(&b.codes) {
                    let d = *nc as f32 * t.scale - *oc as f32 * b.scale;
                    s += d * d;
                }
                acc += s;
            } else {
                let ds = t.scale - b.scale;
                acc += ds * ds * b.nonzero_codes() as f32;
            }
            acc += residual_delta_sq(t, b);
        }
        for (codebook, base_codebook) in self.rosa.iter().zip(&base.rosa) {
            for (v, bv) in codebook.iter().zip(base_codebook) {
                acc += (v - bv) * (v - bv);
            }
        }
        for (scalars, base_scalars) in self.scalars.iter().zip(&base.scalars) {
            for (v, bv) in scalars.to_array().iter().zip(base_scalars.to_array()) {
                acc += (v - bv) * (v - bv);
            }
        }
        acc.sqrt()
    }
    fn same_shape_as(&self, other: &EditableCore) -> bool {
        config_fields(&self.config) == config_fields(&other.config)
            && self.tensors.len() == other.tensors.len()
            && self.rosa.len() == other.rosa.len()
            && self.scalars.len() == other.scalars.len()
            && self
                .tensors
                .iter()
                .zip(&other.tensors)
                .all(|(a, b)| a.name == b.name && a.rows == b.rows && a.cols == b.cols)
    }
}

// ------------------------------------------------------------------
// Snapshot manifest (own Lock-Skill-style record for core bytes)
// ------------------------------------------------------------------

pub fn content_hash(bytes: &[u8]) -> u64 {
    // FNV-1a 64.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Clone, Debug)]
pub struct SnapshotManifest {
    pub len: usize,
    pub crc32: u32,
    pub hash: u64,
    pub tensor_count: usize,
    pub total_codes: usize,
    pub nonzero_fraction: f32,
    pub config_summary: String,
    /// KEIMRC format version of the snapshot (1 or 2).
    pub format_version: u8,
    /// Total ROSA codebook entries across blocks.
    pub rosa_entries: usize,
    /// Total branch scalar params across blocks.
    pub scalar_params: usize,
}
impl SnapshotManifest {
    pub fn of(bytes: &[u8]) -> Result<Self, String> {
        let core = EditableCore::parse(bytes)?;
        Ok(SnapshotManifest {
            len: bytes.len(),
            crc32: crate::session_state::crc32(&bytes[..bytes.len() - 4]),
            hash: content_hash(bytes),
            tensor_count: core.tensors.len(),
            total_codes: core.total_codes(),
            nonzero_fraction: core.nonzero_fraction(),
            config_summary: format!(
                "dim={} blocks={} experts={} top_k={} rank={} trained_steps={}",
                core.config.dim,
                core.config.blocks,
                core.config.experts,
                core.config.top_k,
                core.config.residual_rank,
                core.trained_steps
            ),
            format_version: core.source_version,
            rosa_entries: core.rosa.iter().map(|c| c.len()).sum(),
            scalar_params: core.scalars.len() * ChimeraBlockScalars::COUNT,
        })
    }
    pub fn status_line(&self) -> String {
        format!(
            "snapshot len={} crc32={:08x} hash={:016x} tensors={} codes={} nonzero={:.3} format=KEIMRC{} rosa-entries={} scalar-params={} {}",
            self.len,
            self.crc32,
            self.hash,
            self.tensor_count,
            self.total_codes,
            self.nonzero_fraction,
            self.format_version,
            self.rosa_entries,
            self.scalar_params,
            self.config_summary
        )
    }
    pub fn matches(&self, bytes: &[u8]) -> bool {
        bytes.len() == self.len && content_hash(bytes) == self.hash
    }
}

// ------------------------------------------------------------------
// Edit operators
// ------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct EditRecord {
    pub operator: String,
    pub target: String,
    pub magnitude: f32,
    pub detail: String,
}
impl EditRecord {
    pub fn status_line(&self) -> String {
        format!(
            "{} target={} magnitude={:.6} {}",
            self.operator, self.target, self.magnitude, self.detail
        )
    }
}

fn check_factor(factor: f32, what: &str) -> Result<(), String> {
    if !factor.is_finite() || !(1e-4..=1e4).contains(&factor) {
        return Err(format!(
            "weight editor: {what} factor {factor} out of bounds [1e-4, 1e4]"
        ));
    }
    Ok(())
}

impl EditableCore {
    /// Scale every tensor of a role. `residual_factor` additionally
    /// scales only the residual product (1.0 = whole-matrix scale).
    pub fn scale_role(
        &mut self,
        role: TensorRole,
        factor: f32,
        residual_factor: f32,
    ) -> Result<EditRecord, String> {
        check_factor(factor, "scale_role")?;
        check_factor(residual_factor, "scale_role residual")?;
        let mut n = 0usize;
        for t in self.tensors.iter_mut().filter(|t| t.role == role) {
            t.scale_total(factor);
            if residual_factor != 1.0 {
                t.scale_residual(residual_factor);
            }
            n += 1;
        }
        Ok(EditRecord {
            operator: "scale_role".into(),
            target: role.label().into(),
            magnitude: factor,
            detail: format!("tensors={n} residual_factor={residual_factor:.4}"),
        })
    }
    /// Scale every tensor in one block layer (mixers, router,
    /// experts, Titans, RMA, JEPA).
    pub fn scale_layer(&mut self, layer: usize, factor: f32) -> Result<EditRecord, String> {
        check_factor(factor, "scale_layer")?;
        if layer >= self.config.blocks {
            return Err(format!("weight editor: layer {layer} out of range"));
        }
        let mut n = 0usize;
        for t in self.tensors.iter_mut().filter(|t| t.layer == Some(layer)) {
            t.scale_total(factor);
            n += 1;
        }
        if let Some(codebook) = self.rosa.get_mut(layer) {
            for v in codebook.iter_mut() {
                *v *= factor;
            }
        }
        Ok(EditRecord {
            operator: "scale_layer".into(),
            target: format!("block{layer}"),
            magnitude: factor,
            detail: format!("tensors={n} rosa-codebook-scaled=true"),
        })
    }
    /// Scale one expert's gate/up/down in one layer (all layers when
    /// `layer` is None).
    pub fn scale_expert(
        &mut self,
        layer: Option<usize>,
        expert: usize,
        factor: f32,
    ) -> Result<EditRecord, String> {
        check_factor(factor, "scale_expert")?;
        if expert >= self.config.experts {
            return Err(format!("weight editor: expert {expert} out of range"));
        }
        let mut n = 0usize;
        for t in self.tensors.iter_mut().filter(|t| {
            t.role.is_expert()
                && t.expert == Some(expert)
                && layer.map(|l| t.layer == Some(l)).unwrap_or(true)
        }) {
            t.scale_total(factor);
            n += 1;
        }
        Ok(EditRecord {
            operator: "scale_expert".into(),
            target: format!("expert{expert}"),
            magnitude: factor,
            detail: format!("tensors={n} layer={layer:?}"),
        })
    }
    pub fn scale_tensor(
        &mut self,
        name: &str,
        factor: f32,
        residual_factor: f32,
    ) -> Result<EditRecord, String> {
        check_factor(factor, "scale_tensor")?;
        check_factor(residual_factor, "scale_tensor residual")?;
        let t = self
            .tensor_mut(name)
            .ok_or_else(|| format!("weight editor: no tensor {name}"))?;
        t.scale_total(factor);
        if residual_factor != 1.0 {
            t.scale_residual(residual_factor);
        }
        Ok(EditRecord {
            operator: "scale_tensor".into(),
            target: name.into(),
            magnitude: factor,
            detail: format!("residual_factor={residual_factor:.4}"),
        })
    }
    /// Low-rank delta on a named tensor, replacing its weakest
    /// residual component (see module docs for the rank bound).
    pub fn add_low_rank_delta(
        &mut self,
        name: &str,
        u: &[f32],
        v: &[f32],
        coeff: f32,
    ) -> Result<EditRecord, String> {
        let t = self
            .tensor_mut(name)
            .ok_or_else(|| format!("weight editor: no tensor {name}"))?;
        let sacrificed = t.add_low_rank_replace(u, v, coeff)?;
        let un: f32 = u.iter().map(|x| x * x).sum::<f32>().sqrt();
        let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        Ok(EditRecord {
            operator: "low_rank_delta".into(),
            target: name.into(),
            magnitude: coeff.abs() * un * vn,
            detail: format!("coeff={coeff:.6} sacrificed_component_norm={sacrificed:.6}"),
        })
    }
    /// SuLoRA router tilt: per-expert logit shift via a rank-1
    /// residual delta whose row profile rises/falls across expert
    /// index. Positive tilt biases routing toward higher-index
    /// experts (along the fixed unit direction `direction`, length
    /// dim; a deterministic alternating pattern when None). This is
    /// the meaningful router edit: uniform router scaling cannot
    /// change top-k order.
    pub fn router_tilt(
        &mut self,
        layer: Option<usize>,
        tilt: f32,
        direction: Option<&[f32]>,
    ) -> Result<EditRecord, String> {
        if !tilt.is_finite() || tilt.abs() > 10.0 {
            return Err("weight editor: router tilt out of bounds".into());
        }
        let d = self.config.dim;
        let dir: Vec<f32> = match direction {
            Some(v) => {
                if v.len() != d {
                    return Err("weight editor: router direction length != dim".into());
                }
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                v.iter().map(|x| x / n).collect()
            }
            None => pattern_unit(d, 0x524f_5554),
        };
        let experts = self.config.experts;
        let profile: Vec<f32> = (0..experts)
            .map(|e| (e as f32 - (experts as f32 - 1.0) / 2.0) / experts.max(1) as f32)
            .collect();
        let mut n = 0usize;
        for t in self.tensors.iter_mut().filter(|t| {
            t.role == TensorRole::SuloraRouter && layer.map(|l| t.layer == Some(l)).unwrap_or(true)
        }) {
            t.add_low_rank_replace(&profile, &dir, tilt)?;
            n += 1;
        }
        Ok(EditRecord {
            operator: "router_tilt".into(),
            target: format!("sulora_router layer={layer:?}"),
            magnitude: tilt,
            detail: format!("routers={n}"),
        })
    }
    /// Retune a tensor's ternary scale to the least-squares optimum
    /// against its effective weights over a strided sample:
    /// `scale* = sum(code*eff) / sum(code^2)`, clamped to a
    /// [0.5, 2] ratio. Returns (old, new).
    pub fn retune_scale(&mut self, name: &str, max_sampled: usize) -> Result<(f32, f32), String> {
        let t = self
            .tensor_mut(name)
            .ok_or_else(|| format!("weight editor: no tensor {name}"))?;
        let total = t.rows * t.cols;
        let stride = (total / max_sampled.max(1)).max(1);
        let (mut num, mut den) = (0.0f32, 0.0f32);
        let mut idx = 0usize;
        while idx < total {
            let (r, c) = (idx / t.cols, idx % t.cols);
            let code = t.codes[idx] as f32;
            if code != 0.0 {
                num += code * t.effective_entry(r, c);
                den += code * code;
            }
            idx += stride;
        }
        if den == 0.0 {
            return Ok((t.scale, t.scale));
        }
        let old = t.scale;
        let magnitude = (num / den).abs().clamp(old.abs() * 0.5, old.abs() * 2.0);
        let new = if old >= 0.0 { magnitude } else { -magnitude };
        t.scale = new;
        Ok((old, new))
    }
}

fn pattern_unit(n: usize, salt: u64) -> Vec<f32> {
    let mut state = salt ^ 0x9e37_79b9_7f4a_7c15;
    let mut v: Vec<f32> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state % 2000) as f32 / 1000.0) - 1.0
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    for x in v.iter_mut() {
        *x /= norm;
    }
    v
}


impl EditableCore {
    /// Scale one Chimera branch: its tensors (whole-matrix, plus
    /// optional residual-only factor) and, for ROSA, its codebooks.
    /// Branch scalars are not scaled (they have their own setters;
    /// scaling a decay/eta by a tensor factor would conflate two
    /// different edit axes).
    pub fn scale_branch(
        &mut self,
        branch: ChimeraBranch,
        factor: f32,
        residual_factor: f32,
    ) -> Result<EditRecord, String> {
        check_factor(factor, "scale_branch")?;
        check_factor(residual_factor, "scale_branch residual")?;
        let mut n = 0usize;
        for t in self
            .tensors
            .iter_mut()
            .filter(|t| branch.roles().contains(&t.role))
        {
            t.scale_total(factor);
            if residual_factor != 1.0 {
                t.scale_residual(residual_factor);
            }
            n += 1;
        }
        let mut codebooks = 0usize;
        if branch.has_codebook() {
            for codebook in self.rosa.iter_mut() {
                for v in codebook.iter_mut() {
                    *v *= factor;
                }
                codebooks += 1;
            }
        }
        Ok(EditRecord {
            operator: "scale_branch".into(),
            target: branch.label().into(),
            magnitude: factor,
            detail: format!(
                "tensors={n} codebooks={codebooks} residual_factor={residual_factor:.4}"
            ),
        })
    }
    /// Set one branch scalar on one block (or all blocks when
    /// `block` is None). Validated against scalar bounds.
    pub fn set_scalar(
        &mut self,
        block: Option<usize>,
        name: &str,
        value: f32,
    ) -> Result<EditRecord, String> {
        if !ChimeraBlockScalars::NAMES.contains(&name) {
            return Err(format!("weight editor: unknown scalar {name}"));
        }
        let mut n = 0usize;
        for (i, scalars) in self.scalars.iter_mut().enumerate() {
            if block.map(|b| b == i).unwrap_or(true) {
                scalars
                    .set(name, value)
                    .map_err(|e| format!("weight editor: {e}"))?;
                n += 1;
            }
        }
        if n == 0 {
            return Err(format!("weight editor: block {block:?} out of range"));
        }
        Ok(EditRecord {
            operator: "set_scalar".into(),
            target: format!("{name} block={block:?}"),
            magnitude: value,
            detail: format!("blocks={n}"),
        })
    }
    /// Add a constant to every ROSA codebook entry (all blocks, or
    /// one block). This is the direct codebook-bias edit the search
    /// uses; per-entry edits go through [`Self::set_rosa_entry`].
    pub fn rosa_add(
        &mut self,
        block: Option<usize>,
        delta: f32,
    ) -> Result<EditRecord, String> {
        if !delta.is_finite() || delta.abs() > 10.0 {
            return Err("weight editor: rosa_add delta out of bounds".into());
        }
        let mut n = 0usize;
        for (i, codebook) in self.rosa.iter_mut().enumerate() {
            if block.map(|b| b == i).unwrap_or(true) {
                for v in codebook.iter_mut() {
                    *v += delta;
                }
                n += 1;
            }
        }
        if n == 0 {
            return Err(format!("weight editor: block {block:?} out of range"));
        }
        Ok(EditRecord {
            operator: "rosa_add".into(),
            target: format!("rosa block={block:?}"),
            magnitude: delta,
            detail: format!("codebooks={n} entries={}", n * ROSA_CODEBOOK_LEN),
        })
    }
    /// Set one ROSA codebook entry exactly.
    pub fn set_rosa_entry(
        &mut self,
        block: usize,
        index: usize,
        value: f32,
    ) -> Result<EditRecord, String> {
        if !value.is_finite() {
            return Err("weight editor: rosa entry non-finite".into());
        }
        let codebook = self
            .rosa
            .get_mut(block)
            .ok_or_else(|| format!("weight editor: block {block} out of range"))?;
        let slot = codebook
            .get_mut(index)
            .ok_or_else(|| format!("weight editor: rosa index {index} out of range"))?;
        let old = *slot;
        *slot = value;
        Ok(EditRecord {
            operator: "set_rosa_entry".into(),
            target: format!("block{block}.rosa[{index}]"),
            magnitude: value - old,
            detail: format!("{old:.6} -> {value:.6}"),
        })
    }
}

// -- Pruning -------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct PruneReport {
    pub codes_zeroed: usize,
    pub residual_entries_zeroed: usize,
    pub code_sparsity_before: f32,
    pub code_sparsity_after: f32,
    pub nonzero_fraction_before: f32,
    pub nonzero_fraction_after: f32,
    pub rate: f32,
}
impl PruneReport {
    pub fn status_line(&self) -> String {
        format!(
            "prune rate={:.3} codes-zeroed={} residual-zeroed={} code-sparsity {:.3}->{:.3} nonzero-fraction {:.3}->{:.3}",
            self.rate,
            self.codes_zeroed,
            self.residual_entries_zeroed,
            self.code_sparsity_before,
            self.code_sparsity_after,
            self.nonzero_fraction_before,
            self.nonzero_fraction_after
        )
    }
}

fn hash01(idx: usize, salt: u64) -> f32 {
    let mut h = (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt;
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 32;
    (h % 100_000) as f32 / 100_000.0
}

impl EditableCore {
    /// Prune a fraction `rate` (0..=0.9) of currently-nonzero codes
    /// per tensor (lowest importance first) and the same fraction of
    /// residual entries (smallest magnitude first). Code importance
    /// proxy: residual row/column norms, multiplied by the
    /// activation channel importance when `importance` length
    /// matches the tensor's rows (protects important output
    /// channels). Exact selection for tensors up to 1M codes;
    /// sampled-threshold selection above that (achieved counts are
    /// reported, so the approximation is visible).
    pub fn prune(&mut self, rate: f32, importance: Option<&[f32]>) -> Result<PruneReport, String> {
        if !rate.is_finite() || !(0.0..=0.9).contains(&rate) {
            return Err("weight editor: prune rate out of bounds [0, 0.9]".into());
        }
        let mut report = PruneReport {
            rate,
            nonzero_fraction_before: self.nonzero_fraction(),
            code_sparsity_before: 1.0 - self.nonzero_fraction(),
            ..Default::default()
        };
        if rate == 0.0 {
            report.code_sparsity_after = report.code_sparsity_before;
            report.nonzero_fraction_after = report.nonzero_fraction_before;
            return Ok(report);
        }
        for (ti, t) in self.tensors.iter_mut().enumerate() {
            // Residual entries: smallest magnitude first, exact.
            for vec in [&mut t.res_u, &mut t.res_v] {
                let target = (vec.len() as f32 * rate) as usize;
                if target == 0 {
                    continue;
                }
                let mut order: Vec<usize> = (0..vec.len()).collect();
                order.sort_by(|a, b| {
                    vec[*a]
                        .abs()
                        .partial_cmp(&vec[*b].abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for &i in order.iter().take(target) {
                    if vec[i] != 0.0 {
                        vec[i] = 0.0;
                        report.residual_entries_zeroed += 1;
                    }
                }
            }
            // Codes: lowest importance proxy first.
            let nz = t.nonzero_codes();
            let target = (nz as f32 * rate) as usize;
            if target == 0 {
                continue;
            }
            let row_norm: Vec<f32> = (0..t.rows)
                .map(|r| {
                    (0..t.rank)
                        .map(|k| t.res_u[r * t.rank + k].powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .collect();
            let col_norm: Vec<f32> = (0..t.cols)
                .map(|c| {
                    (0..t.rank)
                        .map(|k| t.res_v[k * t.cols + c].powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .collect();
            let imp = importance.filter(|v| v.len() == t.rows);
            let proxy = |idx: usize| -> f32 {
                let (r, c) = (idx / t.cols, idx % t.cols);
                let mut p = 0.01 + row_norm[r] * col_norm[c];
                if let Some(v) = imp {
                    p *= 0.05 + v[r].abs();
                }
                p + hash01(idx, 0x5052_554e ^ (ti as u64)) * 1e-9
            };
            if t.codes.len() <= 1_000_000 {
                let mut order: Vec<usize> =
                    (0..t.codes.len()).filter(|i| t.codes[*i] != 0).collect();
                order.sort_by(|a, b| {
                    proxy(*a)
                        .partial_cmp(&proxy(*b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for &i in order.iter().take(target) {
                    t.codes[i] = 0;
                    report.codes_zeroed += 1;
                }
            } else {
                // Sampled threshold: estimate the rate-quantile of
                // nonzero proxies, then one pass zeroing at/below it
                // until the target count is reached.
                let stride = (t.codes.len() / 65_536).max(1);
                let mut sample: Vec<f32> = (0..t.codes.len())
                    .step_by(stride)
                    .filter(|i| t.codes[*i] != 0)
                    .map(|i| proxy(i))
                    .collect();
                if sample.is_empty() {
                    continue;
                }
                sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let q = ((sample.len() as f32 * rate) as usize).min(sample.len() - 1);
                let threshold = sample[q];
                let mut done = 0usize;
                for i in 0..t.codes.len() {
                    if done >= target {
                        break;
                    }
                    if t.codes[i] != 0 && proxy(i) <= threshold {
                        t.codes[i] = 0;
                        done += 1;
                    }
                }
                report.codes_zeroed += done;
            }
        }
        report.nonzero_fraction_after = self.nonzero_fraction();
        report.code_sparsity_after = 1.0 - report.nonzero_fraction_after;
        Ok(report)
    }
}

// -- Ternary threshold tuning --------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryMode {
    /// Zero codes whose effective weight crossed the half-scale
    /// threshold become sign(effective).
    PromoteZeros,
    /// Nonzero codes whose effective weight fell inside the
    /// half-scale band become zero.
    DemoteWeak,
    Both,
}

#[derive(Clone, Debug, Default)]
pub struct TernaryReport {
    pub promoted: usize,
    pub demoted: usize,
    pub scanned: usize,
    pub rate: f32,
}
impl TernaryReport {
    pub fn status_line(&self) -> String {
        format!(
            "ternary-tune rate={:.3} scanned={} promoted={} demoted={}",
            self.rate, self.scanned, self.promoted, self.demoted
        )
    }
}

impl EditableCore {
    /// Ternary threshold/quantization tuning. The pre-quantization
    /// weights are not stored, so this is a documented proxy:
    /// requantize the effective weight (ternary + residual) against
    /// the half-scale threshold and flip codes that cross it,
    /// largest margin first, at most `rate` of scanned eligible
    /// entries per tensor. Scanning is strided to at most
    /// `max_scanned_per_tensor` entries per tensor (low-RAM /
    /// latency bound). Flipping a code moves the effective weight
    /// by one scale step; the residual is left as-is (that move is
    /// the edit the search evaluates).
    pub fn ternary_tune(
        &mut self,
        rate: f32,
        mode: TernaryMode,
        max_scanned_per_tensor: usize,
    ) -> Result<TernaryReport, String> {
        if !rate.is_finite() || !(0.0..=0.5).contains(&rate) {
            return Err("weight editor: ternary rate out of bounds [0, 0.5]".into());
        }
        let mut report = TernaryReport {
            rate,
            ..Default::default()
        };
        if rate == 0.0 {
            return Ok(report);
        }
        for t in self.tensors.iter_mut() {
            let total = t.rows * t.cols;
            let stride = (total / max_scanned_per_tensor.max(1)).max(1);
            let half = t.scale.abs() * 0.5;
            if half == 0.0 {
                continue;
            }
            // (margin, idx, new_code)
            let mut candidates: Vec<(f32, usize, i8)> = Vec::new();
            let mut eligible = 0usize;
            let mut idx = 0usize;
            while idx < total {
                report.scanned += 1;
                let code = t.codes[idx];
                let (r, c) = (idx / t.cols, idx % t.cols);
                let eff = code as f32 * t.scale + t.residual_entry(r, c);
                match mode {
                    TernaryMode::PromoteZeros | TernaryMode::Both if code == 0 => {
                        eligible += 1;
                        if eff.abs() > half {
                            candidates.push((eff.abs() - half, idx, eff.signum() as i8));
                        }
                    }
                    _ => {}
                }
                match mode {
                    TernaryMode::DemoteWeak | TernaryMode::Both if code != 0 => {
                        eligible += 1;
                        if eff.abs() < half {
                            candidates.push((half - eff.abs(), idx, 0));
                        }
                    }
                    _ => {}
                }
                idx += stride;
            }
            let cap = (eligible as f32 * rate) as usize;
            candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, idx, new_code) in candidates.into_iter().take(cap) {
                if t.codes[idx] == 0 && new_code != 0 {
                    report.promoted += 1;
                } else if t.codes[idx] != 0 && new_code == 0 {
                    report.demoted += 1;
                }
                t.codes[idx] = new_code;
            }
        }
        Ok(report)
    }
}

// -- Task-vector arithmetic ----------------------------------------

/// Adapter/task-vector arithmetic: `base + coeff * (other - base)`.
/// `coeff` 1 = other, 0 = base, 0.5 = interpolate, -1 = subtract
/// the task vector, >1 = extrapolate. Scales and residuals move
/// linearly; differing codes move by deterministic dithered
/// rounding (fractional coefficients flip a hashed fraction of the
/// differing codes). Both snapshots must share config and shapes.
pub fn task_vector(
    base: &EditableCore,
    other: &EditableCore,
    coeff: f32,
) -> Result<EditableCore, String> {
    if !coeff.is_finite() || coeff.abs() > 4.0 {
        return Err("weight editor: task-vector coeff out of bounds [-4, 4]".into());
    }
    if !base.same_shape_as(other) {
        return Err("weight editor: task-vector snapshots have different shapes".into());
    }
    if coeff == 0.0 {
        return Ok(base.clone());
    }
    if coeff == 1.0 {
        return Ok(other.clone());
    }
    let mut out = base.clone();
    for (dst, (bv, ov)) in out
        .rosa
        .iter_mut()
        .flat_map(|c| c.iter_mut())
        .zip(base.rosa.iter().flat_map(|c| c.iter()).zip(other.rosa.iter().flat_map(|c| c.iter())))
    {
        *dst = bv + coeff * (ov - bv);
    }
    for (dst, (bv, ov)) in out.scalars.iter_mut().zip(base.scalars.iter().zip(&other.scalars)) {
        let mut arr = dst.to_array();
        for (slot, (b, o)) in arr.iter_mut().zip(bv.to_array().iter().zip(ov.to_array())) {
            *slot = b + coeff * (o - b);
        }
        *dst = ChimeraBlockScalars::from_array(arr);
    }
    for (ti, (t, b, o)) in out
        .tensors
        .iter_mut()
        .zip(&base.tensors)
        .zip(&other.tensors)
        .map(|((t, b), o)| (t, b, o))
        .enumerate()
    {
        t.scale = b.scale + coeff * (o.scale - b.scale);
        for (dst, (bv, ov)) in t.res_u.iter_mut().zip(b.res_u.iter().zip(&o.res_u)) {
            *dst = bv + coeff * (ov - bv);
        }
        for (dst, (bv, ov)) in t.res_v.iter_mut().zip(b.res_v.iter().zip(&o.res_v)) {
            *dst = bv + coeff * (ov - bv);
        }
        for (idx, (dst, (bc, oc))) in t
            .codes
            .iter_mut()
            .zip(b.codes.iter().zip(&o.codes))
            .enumerate()
        {
            if bc != oc {
                let dither = hash01(idx, 0x5441_534b ^ (ti as u64)) - 0.5;
                let v = *bc as f32 + coeff * (*oc as f32 - *bc as f32) + dither * 0.999;
                *dst = v.round().clamp(-1.0, 1.0) as i8;
            }
        }
    }
    Ok(out)
}

// -- Adapter delta export / import ---------------------------------
//
// KEIMWD2 format: magic "KEIMWD2\0", base hash u64, base len u64,
// 10 config u64s, tensor count u64, then per tensor: role u8,
// layer i64, expert i64, rows u64, cols u64, new scale f32, sparse
// code changes (count u64; idx u64 + code i8), sparse res_u changes
// (count u64; idx u64 + value f32), sparse res_v changes; then per
// block: sparse ROSA codebook changes (count u64; idx u64 + value
// f32) and the full 15 branch scalars (f32). Legacy KEIMWD1 (no
// ROSA/scalar section) still applies, leaving them at base values.
// New values (not arithmetic deltas) are stored so applying a delta
// to its base reproduces the edited core byte-exact. CRC-32 trailer.

pub fn export_delta(base_bytes: &[u8], edited: &EditableCore) -> Result<Vec<u8>, String> {
    let base = EditableCore::parse(base_bytes)?;
    if !base.same_shape_as(edited) {
        return Err("weight editor: delta base/edited shapes differ".into());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"KEIMWD2\0");
    out.extend_from_slice(&content_hash(base_bytes).to_le_bytes());
    out.extend_from_slice(&(base_bytes.len() as u64).to_le_bytes());
    for v in config_fields(&base.config) {
        out.extend_from_slice(&(v as u64).to_le_bytes());
    }
    out.extend_from_slice(&(base.tensors.len() as u64).to_le_bytes());
    for (t, b) in edited.tensors.iter().zip(&base.tensors) {
        out.push(t.role.code());
        out.extend_from_slice(&(t.layer.map(|l| l as i64).unwrap_or(-1)).to_le_bytes());
        out.extend_from_slice(&(t.expert.map(|e| e as i64).unwrap_or(-1)).to_le_bytes());
        out.extend_from_slice(&(t.rows as u64).to_le_bytes());
        out.extend_from_slice(&(t.cols as u64).to_le_bytes());
        out.extend_from_slice(&t.scale.to_le_bytes());
        let code_changes: Vec<(usize, i8)> = t
            .codes
            .iter()
            .zip(&b.codes)
            .enumerate()
            .filter(|(_, (n, o))| n != o)
            .map(|(i, (n, _))| (i, *n))
            .collect();
        out.extend_from_slice(&(code_changes.len() as u64).to_le_bytes());
        for (idx, code) in code_changes {
            out.extend_from_slice(&(idx as u64).to_le_bytes());
            out.push(code as u8);
        }
        for (new, old) in [(&t.res_u, &b.res_u), (&t.res_v, &b.res_v)] {
            let changes: Vec<(usize, f32)> = new
                .iter()
                .zip(old)
                .enumerate()
                .filter(|(_, (n, o))| n.to_bits() != o.to_bits())
                .map(|(i, (n, _))| (i, *n))
                .collect();
            out.extend_from_slice(&(changes.len() as u64).to_le_bytes());
            for (idx, v) in changes {
                out.extend_from_slice(&(idx as u64).to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    for block in 0..edited.config.blocks {
        let (new, old) = (&edited.rosa[block], &base.rosa[block]);
        let changes: Vec<(usize, f32)> = new
            .iter()
            .zip(old)
            .enumerate()
            .filter(|(_, (n, o))| n.to_bits() != o.to_bits())
            .map(|(i, (n, _))| (i, *n))
            .collect();
        out.extend_from_slice(&(changes.len() as u64).to_le_bytes());
        for (idx, v) in changes {
            out.extend_from_slice(&(idx as u64).to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in edited.scalars[block].to_array() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let crc = crate::session_state::crc32(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Apply an exported delta to a base snapshot. Fail closed on CRC,
/// shape, index, code, or finiteness errors. With `strict_base`,
/// the base bytes must hash-match the base the delta was exported
/// against.
pub fn apply_delta(
    base_bytes: &[u8],
    delta: &[u8],
    strict_base: bool,
) -> Result<EditableCore, String> {
    if delta.len() < 8 + 8 + 8 + 10 * 8 + 8 + 4
        || (&delta[..8] != b"KEIMWD1\0" && &delta[..8] != b"KEIMWD2\0")
    {
        return Err("weight editor: bad KEIMWD delta magic".into());
    }
    let delta_version = if &delta[..8] == b"KEIMWD2\0" { 2 } else { 1 };
    let (body, crc_bytes) = delta.split_at(delta.len() - 4);
    let stored = u32::from_le_bytes(crc_bytes.try_into().unwrap());
    if crate::session_state::crc32(body) != stored {
        return Err("weight editor: delta CRC mismatch (fail closed)".into());
    }
    let mut pos = 8usize;
    let read_u64 = |pos: &mut usize| -> Result<u64, String> {
        let v = body
            .get(*pos..*pos + 8)
            .ok_or("weight editor: delta truncated")?;
        *pos += 8;
        Ok(u64::from_le_bytes(v.try_into().unwrap()))
    };
    let base_hash = read_u64(&mut pos)?;
    let base_len = read_u64(&mut pos)? as usize;
    if strict_base && (base_hash != content_hash(base_bytes) || base_len != base_bytes.len()) {
        return Err("weight editor: delta base hash mismatch (strict)".into());
    }
    let mut cfg = [0usize; 10];
    for slot in cfg.iter_mut() {
        *slot = usize::try_from(read_u64(&mut pos)?)
            .map_err(|_| "weight editor: delta integer overflow".to_string())?;
    }
    let tensor_count = read_u64(&mut pos)? as usize;
    let mut core = EditableCore::parse(base_bytes)?;
    if config_fields(&core.config) != cfg || tensor_count != core.tensors.len() {
        return Err("weight editor: delta config/tensor count mismatch".into());
    }
    for t in core.tensors.iter_mut() {
        let role_code = *body.get(pos).ok_or("weight editor: delta truncated")?;
        pos += 1;
        let role = TensorRole::from_code(role_code).ok_or("weight editor: delta bad role code")?;
        let layer = read_u64(&mut pos)? as i64;
        let expert = read_u64(&mut pos)? as i64;
        let rows = read_u64(&mut pos)? as usize;
        let cols = read_u64(&mut pos)? as usize;
        if role != t.role
            || layer != t.layer.map(|l| l as i64).unwrap_or(-1)
            || expert != t.expert.map(|e| e as i64).unwrap_or(-1)
            || rows != t.rows
            || cols != t.cols
        {
            return Err(format!(
                "weight editor: delta tensor {} header mismatch",
                t.name
            ));
        }
        let scale = f32::from_le_bytes(
            body.get(pos..pos + 4)
                .ok_or("weight editor: delta truncated")?
                .try_into()
                .unwrap(),
        );
        pos += 4;
        if !scale.is_finite() {
            return Err("weight editor: delta non-finite scale".into());
        }
        t.scale = scale;
        let n_changes = read_u64(&mut pos)? as usize;
        if n_changes > t.codes.len() {
            return Err("weight editor: delta code change count out of bounds".into());
        }
        let mut last: Option<usize> = None;
        for _ in 0..n_changes {
            let idx = read_u64(&mut pos)? as usize;
            let code = *body.get(pos).ok_or("weight editor: delta truncated")? as i8;
            pos += 1;
            if idx >= t.codes.len() || !(-1..=1).contains(&code) {
                return Err("weight editor: delta code change out of bounds".into());
            }
            if last.map(|l| idx <= l).unwrap_or(false) {
                return Err("weight editor: delta code indices not increasing".into());
            }
            last = Some(idx);
            t.codes[idx] = code;
        }
        for vec in [&mut t.res_u, &mut t.res_v] {
            let n = read_u64(&mut pos)? as usize;
            if n > vec.len() {
                return Err("weight editor: delta residual change count out of bounds".into());
            }
            let mut last: Option<usize> = None;
            for _ in 0..n {
                let idx = read_u64(&mut pos)? as usize;
                let v = f32::from_le_bytes(
                    body.get(pos..pos + 4)
                        .ok_or("weight editor: delta truncated")?
                        .try_into()
                        .unwrap(),
                );
                pos += 4;
                if idx >= vec.len() || !v.is_finite() {
                    return Err("weight editor: delta residual change out of bounds".into());
                }
                if last.map(|l| idx <= l).unwrap_or(false) {
                    return Err("weight editor: delta residual indices not increasing".into());
                }
                last = Some(idx);
                vec[idx] = v;
            }
        }
    }
    if delta_version >= 2 {
        for block in 0..core.config.blocks {
            let n = read_u64(&mut pos)? as usize;
            if n > core.rosa[block].len() {
                return Err("weight editor: delta ROSA change count out of bounds".into());
            }
            let mut last: Option<usize> = None;
            for _ in 0..n {
                let idx = read_u64(&mut pos)? as usize;
                let v = f32::from_le_bytes(
                    body.get(pos..pos + 4)
                        .ok_or("weight editor: delta truncated")?
                        .try_into()
                        .unwrap(),
                );
                pos += 4;
                if idx >= core.rosa[block].len() || !v.is_finite() {
                    return Err("weight editor: delta ROSA change out of bounds".into());
                }
                if last.map(|l| idx <= l).unwrap_or(false) {
                    return Err("weight editor: delta ROSA indices not increasing".into());
                }
                last = Some(idx);
                core.rosa[block][idx] = v;
            }
            let mut arr = [0.0f32; ChimeraBlockScalars::COUNT];
            for v in arr.iter_mut() {
                *v = f32::from_le_bytes(
                    body.get(pos..pos + 4)
                        .ok_or("weight editor: delta truncated")?
                        .try_into()
                        .unwrap(),
                );
                pos += 4;
            }
            core.scalars[block] = ChimeraBlockScalars::from_array(arr);
            core.scalars[block]
                .validate()
                .map_err(|e| format!("weight editor: delta block{block} {e}"))?;
        }
    }
    if pos != body.len() {
        return Err("weight editor: delta trailing bytes".into());
    }
    Ok(core)
}

// ------------------------------------------------------------------
// Verified tasks and objective
// ------------------------------------------------------------------

/// One verified held-out task for the editor objective. Supplied by
/// the caller from curriculum/canary material — never a benchmark
/// suite. At least one of `target_latent` / `expected_numeric` must
/// be present.
#[derive(Clone, Debug)]
pub struct VerifiedTask {
    pub label: String,
    pub anchor: Vec<f32>,
    pub target_latent: Option<Vec<f32>>,
    pub expected_numeric: Option<f32>,
    pub weight: f32,
}
impl VerifiedTask {
    pub fn latent(label: &str, anchor: Vec<f32>, target: Vec<f32>) -> Self {
        VerifiedTask {
            label: label.into(),
            anchor,
            target_latent: Some(target),
            expected_numeric: None,
            weight: 1.0,
        }
    }
    pub fn numeric(label: &str, anchor: Vec<f32>, expected: f32) -> Self {
        VerifiedTask {
            label: label.into(),
            anchor,
            target_latent: None,
            expected_numeric: Some(expected),
            weight: 1.0,
        }
    }
    /// Anchor = embed(query), target = embed(answer), using the
    /// core's own concept bridge.
    pub fn from_text(core: &ReasoningCore, query: &str, answer: &str) -> Self {
        VerifiedTask::latent(
            query,
            core.embed(query, &[0.0; 32]),
            core.embed(answer, &[0.0; 32]),
        )
    }
    fn validate(&self, dim: usize) -> Result<(), String> {
        if self.anchor.len() != dim || self.anchor.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "weight editor: task '{}' anchor length/finiteness invalid",
                self.label
            ));
        }
        if let Some(t) = &self.target_latent {
            if t.len() != dim || t.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "weight editor: task '{}' target length/finiteness invalid",
                    self.label
                ));
            }
        }
        if let Some(expected) = self.expected_numeric {
            if !expected.is_finite() {
                return Err(format!(
                    "weight editor: task '{}' expected_numeric non-finite",
                    self.label
                ));
            }
        }
        if self.target_latent.is_none() && self.expected_numeric.is_none() {
            return Err(format!(
                "weight editor: task '{}' has no target",
                self.label
            ));
        }
        if !self.weight.is_finite() || self.weight <= 0.0 {
            return Err(format!(
                "weight editor: task '{}' weight invalid",
                self.label
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct ObjectiveReport {
    /// Weighted mean task loss (latent MSE + numeric relative
    /// squared error, whichever each task carries).
    pub task_loss: f32,
    pub latent_mse: f32,
    pub numeric_error: f32,
    pub tasks: usize,
    pub nonzero_fraction: f32,
    pub resident_bytes: usize,
    pub serialized_len: usize,
}
impl ObjectiveReport {
    pub fn status_line(&self) -> String {
        format!(
            "objective task-loss={:.6} latent-mse={:.6} numeric-err={:.6} tasks={} nonzero={:.3} resident={}B serialized={}B",
            self.task_loss,
            self.latent_mse,
            self.numeric_error,
            self.tasks,
            self.nonzero_fraction,
            self.resident_bytes,
            self.serialized_len
        )
    }
}

struct EvalOutcome {
    task_loss: f32,
    latent_mse: f32,
    numeric_error: f32,
    predictions: Vec<Vec<f32>>,
}

fn eval_core_on_tasks(
    core: &ReasoningCore,
    tasks: &[VerifiedTask],
    preset: ReasoningPreset,
    want_predictions: bool,
) -> EvalOutcome {
    let (mut loss, mut wsum) = (0.0f32, 0.0f32);
    let (mut mse_sum, mut mse_n) = (0.0f32, 0usize);
    let (mut num_sum, mut num_n) = (0.0f32, 0usize);
    let mut predictions = Vec::new();
    for task in tasks {
        let out = core.reason(&task.anchor, preset, task.expected_numeric, &[]);
        let mut task_loss = 0.0f32;
        if let Some(target) = &task.target_latent {
            let mse = out
                .latent
                .iter()
                .zip(target)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / target.len().max(1) as f32;
            task_loss += mse;
            mse_sum += mse;
            mse_n += 1;
        }
        if let Some(expected) = task.expected_numeric {
            let rel = (out.numeric - expected) / expected.abs().max(1.0);
            let err = (rel * rel).min(10.0);
            task_loss += err;
            num_sum += err;
            num_n += 1;
        }
        loss += task.weight * task_loss;
        wsum += task.weight;
        if want_predictions {
            predictions.push(out.latent);
        }
    }
    let task_loss = if wsum > 0.0 { loss / wsum } else { 0.0 };
    EvalOutcome {
        task_loss,
        latent_mse: if mse_n > 0 {
            mse_sum / mse_n as f32
        } else {
            0.0
        },
        numeric_error: if num_n > 0 {
            num_sum / num_n as f32
        } else {
            0.0
        },
        predictions,
    }
}

/// Evaluate serialized core bytes on verified tasks (task loss only;
/// search penalties are applied inside a session).
pub fn evaluate_objective(
    core_bytes: &[u8],
    tasks: &[VerifiedTask],
    preset: ReasoningPreset,
) -> Result<ObjectiveReport, String> {
    let editable = EditableCore::parse(core_bytes)?;
    for t in tasks {
        t.validate(editable.config.dim)?;
    }
    let core = ReasoningCore::from_bytes(core_bytes)?;
    let ev = eval_core_on_tasks(&core, tasks, preset, false);
    Ok(ObjectiveReport {
        task_loss: ev.task_loss,
        latent_mse: ev.latent_mse,
        numeric_error: ev.numeric_error,
        tasks: tasks.len(),
        nonzero_fraction: editable.nonzero_fraction(),
        resident_bytes: editable.resident_bytes(),
        serialized_len: core_bytes.len(),
    })
}

/// Activation-guided channel importance (proxy, see module docs):
/// mean |anchor| + |embed(text)| + |reason latent| per channel over
/// probe tasks/texts, normalized so the maximum channel is 1.
/// Length = core dim. Use it to protect important rows when
/// pruning and to align low-rank delta directions.
pub fn activation_importance(
    core_bytes: &[u8],
    tasks: &[VerifiedTask],
    texts: &[&str],
    preset: ReasoningPreset,
) -> Result<Vec<f32>, String> {
    let editable = EditableCore::parse(core_bytes)?;
    let dim = editable.config.dim;
    let core = ReasoningCore::from_bytes(core_bytes)?;
    let mut acc = vec![0.0f32; dim];
    let mut probes = 0usize;
    for task in tasks {
        task.validate(dim)?;
        let out = core.reason(&task.anchor, preset, None, &[]);
        for i in 0..dim {
            acc[i] += task.anchor[i].abs() + out.latent[i].abs();
        }
        probes += 1;
    }
    for text in texts {
        let emb = core.embed(text, &[0.0; 32]);
        let out = core.reason(&emb, preset, None, &[]);
        for i in 0..dim {
            acc[i] += emb[i].abs() + out.latent[i].abs();
        }
        probes += 1;
    }
    if probes == 0 {
        return Err("weight editor: no probes for activation importance".into());
    }
    let max = acc.iter().cloned().fold(0.0f32, f32::max).max(1e-9);
    Ok(acc.iter().map(|v| v / max).collect())
}

#[derive(Clone, Debug)]
pub struct RoleSensitivity {
    pub role: TensorRole,
    /// Task-loss change when the role is scaled by `1 + epsilon`
    /// (negative = scaling up helps).
    pub delta_loss: f32,
}

/// Objective sensitivity per role: finite-difference probe scaling
/// each role by `1 + epsilon` and measuring task-loss change.
/// Costs one evaluation per role (16). Sorted by |delta| descending
/// so edit effort can be weighted toward sensitive roles.
pub fn role_sensitivity(
    core_bytes: &[u8],
    tasks: &[VerifiedTask],
    preset: ReasoningPreset,
    epsilon: f32,
) -> Result<Vec<RoleSensitivity>, String> {
    if tasks.is_empty() {
        return Err("weight editor: sensitivity needs tasks".into());
    }
    if !epsilon.is_finite() || epsilon == 0.0 || epsilon.abs() > 0.5 {
        return Err("weight editor: sensitivity epsilon out of bounds".into());
    }
    let base = evaluate_objective(core_bytes, tasks, preset)?.task_loss;
    let mut editable = EditableCore::parse(core_bytes)?;
    let mut out = Vec::new();
    for role in TensorRole::all() {
        // Save exact state of this role's tensors, scale, evaluate,
        // restore byte-exact.
        let saved: Vec<(usize, f32, Vec<f32>)> = editable
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| t.role == role)
            .map(|(i, t)| (i, t.scale, t.res_u.clone()))
            .collect();
        editable.scale_role(role, 1.0 + epsilon, 1.0)?;
        let bytes = editable.to_bytes();
        let loss = evaluate_objective(&bytes, tasks, preset)?.task_loss;
        for (i, scale, res_u) in saved {
            editable.tensors[i].scale = scale;
            editable.tensors[i].res_u = res_u;
        }
        out.push(RoleSensitivity {
            role,
            delta_loss: loss - base,
        });
    }
    out.sort_by(|a, b| {
        b.delta_loss
            .abs()
            .partial_cmp(&a.delta_loss.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(out)
}

/// Closed-form optimal readout scale for latent MSE on the given
/// tasks: scaling readout scale + residual scales the whole readout
/// output, so with base predictions `p` and targets `t`,
/// `s* = sum(p.t) / sum(p.p)`. Returns None when no latent targets.
pub fn analytic_readout_scale(
    core_bytes: &[u8],
    tasks: &[VerifiedTask],
    preset: ReasoningPreset,
) -> Result<Option<f32>, String> {
    let editable = EditableCore::parse(core_bytes)?;
    for t in tasks {
        t.validate(editable.config.dim)?;
    }
    let core = ReasoningCore::from_bytes(core_bytes)?;
    let ev = eval_core_on_tasks(&core, tasks, preset, true);
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for (task, pred) in tasks.iter().zip(&ev.predictions) {
        if let Some(target) = &task.target_latent {
            for (p, t) in pred.iter().zip(target) {
                num += task.weight * p * t;
                den += task.weight * p * p;
            }
        }
    }
    if den <= 1e-12 {
        return Ok(None);
    }
    Ok(Some((num / den).clamp(0.05, 20.0)))
}


// ------------------------------------------------------------------
// Memory-specific verified objective tasks
// ------------------------------------------------------------------
//
// Deterministic latent proxy tasks for the Chimera memory
// branches. Honest bounds: the reasoning core's branches are
// ephemeral scratch (no episodic write inside `reason()`), so
// these tasks encode the memory situation in the anchor latent
// (key / interference / chain / update text through the concept
// bridge, or a ChimeraState shared trace projected to core dim)
// and score the output latent against the value latent. They
// measure whether weight edits move recall behaviour in the
// verified direction on held-out facts; they are not a memory
// benchmark and create no knowledge. No benchmark suites are
// touched (Stanley protocol).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTaskKind {
    AssociativeRecall,
    DelayedRecall,
    MultiHop,
    ContradictionUpdate,
    CrossTierTrace,
}
impl MemoryTaskKind {
    pub fn all() -> [MemoryTaskKind; 5] {
        [
            MemoryTaskKind::AssociativeRecall,
            MemoryTaskKind::DelayedRecall,
            MemoryTaskKind::MultiHop,
            MemoryTaskKind::ContradictionUpdate,
            MemoryTaskKind::CrossTierTrace,
        ]
    }
    pub fn label(self) -> &'static str {
        match self {
            MemoryTaskKind::AssociativeRecall => "associative_recall",
            MemoryTaskKind::DelayedRecall => "delayed_recall",
            MemoryTaskKind::MultiHop => "multi_hop",
            MemoryTaskKind::ContradictionUpdate => "contradiction_update",
            MemoryTaskKind::CrossTierTrace => "cross_tier_trace",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemoryTask {
    pub kind: MemoryTaskKind,
    pub label: String,
    pub anchor: Vec<f32>,
    pub target: Vec<f32>,
    /// Latent that should fade (distractor / intermediate hop /
    /// superseded value), when the kind has one.
    pub stale: Option<Vec<f32>>,
    pub weight: f32,
    /// Interference steps encoded in the anchor (delayed recall).
    pub interference_steps: usize,
}
impl MemoryTask {
    /// Loss of a predicted latent: MSE to target plus a stale-fade
    /// hinge `0.05 * relu(cos(pred, stale) - cos(pred, target))`
    /// (the stale fact must not win over the current one).
    pub fn loss(&self, pred: &[f32]) -> f32 {
        let mse = pred
            .iter()
            .zip(&self.target)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / self.target.len().max(1) as f32;
        let stale_penalty = match &self.stale {
            Some(stale) => {
                let cos = |a: &[f32], b: &[f32]| {
                    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
                    for (x, y) in a.iter().zip(b) {
                        dot += x * y;
                        na += x * x;
                        nb += y * y;
                    }
                    dot / (na.sqrt() * nb.sqrt()).max(1e-9)
                };
                0.05 * (cos(pred, stale) - cos(pred, &self.target)).max(0.0)
            }
            None => 0.0,
        };
        mse + stale_penalty
    }
    /// Convert to a search [`VerifiedTask`]. The stale latent is
    /// folded into the effective target (`target - 0.35*stale`) so
    /// the plain latent-MSE search objective also penalizes
    /// recalling the stale fact; [`Self::loss`] remains the exact
    /// reported memory loss.
    pub fn to_verified(&self) -> VerifiedTask {
        let target = match &self.stale {
            Some(stale) => self
                .target
                .iter()
                .zip(stale)
                .map(|(t, s)| t - 0.35 * s)
                .collect(),
            None => self.target.clone(),
        };
        let mut task = VerifiedTask::latent(&self.label, self.anchor.clone(), target);
        task.weight = self.weight;
        task
    }
}

#[derive(Clone, Debug, Default)]
pub struct MemoryTaskSet {
    pub search: Vec<MemoryTask>,
    pub held_out: Vec<MemoryTask>,
}
impl MemoryTaskSet {
    pub fn verified_search(&self) -> Vec<VerifiedTask> {
        self.search.iter().map(|t| t.to_verified()).collect()
    }
    pub fn verified_held_out(&self) -> Vec<VerifiedTask> {
        self.held_out.iter().map(|t| t.to_verified()).collect()
    }
}

#[derive(Clone, Debug, Default)]
pub struct MemoryObjectiveReport {
    pub loss: f32,
    pub tasks: usize,
    /// (kind label, mean loss, task count) per kind present.
    pub per_kind: Vec<(String, f32, usize)>,
}
impl MemoryObjectiveReport {
    pub fn status_line(&self) -> String {
        let kinds = self
            .per_kind
            .iter()
            .map(|(k, l, n)| format!("{k}={l:.6}(n={n})"))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "memory-objective loss={:.6} tasks={} {}",
            self.loss, self.tasks, kinds
        )
    }
}

/// Evaluate serialized core bytes on memory tasks (exact
/// [`MemoryTask::loss`], incl. stale-fade hinge).
pub fn evaluate_memory_objective(
    core_bytes: &[u8],
    tasks: &[MemoryTask],
    preset: ReasoningPreset,
) -> Result<MemoryObjectiveReport, String> {
    let editable = EditableCore::parse(core_bytes)?;
    let core = ReasoningCore::from_bytes(core_bytes)?;
    let (mut loss, mut wsum) = (0.0f32, 0.0f32);
    let mut per_kind: Vec<(String, f32, usize)> = Vec::new();
    for task in tasks {
        if task.anchor.len() != editable.config.dim || task.target.len() != editable.config.dim {
            return Err(format!(
                "weight editor: memory task '{}' dim mismatch",
                task.label
            ));
        }
        let out = core.reason(&task.anchor, preset, None, &[]);
        let l = task.loss(&out.latent);
        loss += task.weight * l;
        wsum += task.weight;
        match per_kind.iter_mut().find(|(k, _, _)| k == task.kind.label()) {
            Some(entry) => {
                entry.1 += l;
                entry.2 += 1;
            }
            None => per_kind.push((task.kind.label().to_string(), l, 1)),
        }
    }
    for entry in per_kind.iter_mut() {
        entry.1 /= entry.2.max(1) as f32;
    }
    Ok(MemoryObjectiveReport {
        loss: if wsum > 0.0 { loss / wsum } else { 0.0 },
        tasks: tasks.len(),
        per_kind,
    })
}

const MEMORY_WORDS: &[&str] = &[
    "amber", "basalt", "cedar", "delta", "ember", "flint", "garnet", "harbor", "indigo",
    "jasper", "kepler", "lumen", "magnet", "nickel", "onyx", "prism", "quartz", "ridge",
    "sable", "topaz", "umbra", "velvet", "willow", "xenon", "yonder", "zephyr", "atlas",
    "birch", "cobalt", "dune", "elm", "fjord",
];

fn memory_fact(i: usize) -> (String, String) {
    let key = format!(
        "{} {} {}",
        MEMORY_WORDS[i % MEMORY_WORDS.len()],
        MEMORY_WORDS[(i / MEMORY_WORDS.len() + 7) % MEMORY_WORDS.len()],
        i
    );
    let value = format!(
        "{} {} {}",
        MEMORY_WORDS[(i * 5 + 3) % MEMORY_WORDS.len()],
        MEMORY_WORDS[(i * 11 + 13) % MEMORY_WORDS.len()],
        (i * 37) % 900 + 100
    );
    (key, value)
}

/// Deterministic memory task set: `per_kind` tasks of each of the
/// five kinds in the search split and the same count on disjoint
/// held-out facts (held-out fact indices offset by 100_000).
/// Anchors/targets are concept-bridge latents of the core itself;
/// cross-tier tasks record key/value traces on a real
/// [`ChimeraState`] bus (Tier 1, 32-dim) and project them to core
/// dim with the bus's documented `project_up`.
pub fn memory_task_set(
    core: &ReasoningCore,
    per_kind: usize,
    seed_offset: usize,
) -> MemoryTaskSet {
    let dim = core.config.dim;
    let mk = |base: usize| -> Vec<MemoryTask> {
        let mut tasks = Vec::new();
        for i in 0..per_kind {
            let idx = base + seed_offset + i * 17;
            let (key, value) = memory_fact(idx);
            // Associative recall: key -> value.
            tasks.push(MemoryTask {
                kind: MemoryTaskKind::AssociativeRecall,
                label: format!("recall {key}"),
                anchor: core.embed(&format!("recall fact: {key} ->"), &[0.0; 32]),
                target: core.embed(&value, &[0.0; 32]),
                stale: None,
                weight: 1.0,
                interference_steps: 0,
            });
            // Delayed recall vs forgetting: interference facts are
            // encoded between storage and recall; the distractor
            // value is the stale latent that should fade.
            let (dkey, dvalue) = memory_fact(idx + 500_001);
            let (dkey2, _) = memory_fact(idx + 500_101);
            tasks.push(MemoryTask {
                kind: MemoryTaskKind::DelayedRecall,
                label: format!("delayed recall {key} after interference"),
                anchor: core.embed(
                    &format!(
                        "stored {key} is {value}; interference {dkey} is {dvalue}; interference {dkey2}; recall {key} ->"
                    ),
                    &[0.0; 32],
                ),
                target: core.embed(&value, &[0.0; 32]),
                stale: Some(core.embed(&dvalue, &[0.0; 32])),
                weight: 1.0,
                interference_steps: 2,
            });
            // Multi-hop chain A -> B -> C: recall C, B is stale.
            let (bkey, cvalue) = memory_fact(idx + 600_001);
            tasks.push(MemoryTask {
                kind: MemoryTaskKind::MultiHop,
                label: format!("chain {key} -> {bkey} -> ?"),
                anchor: core.embed(
                    &format!("chain: {key} leads to {bkey}; {bkey} leads to {cvalue}; {key} ultimately leads to"),
                    &[0.0; 32],
                ),
                target: core.embed(&cvalue, &[0.0; 32]),
                stale: Some(core.embed(&bkey, &[0.0; 32])),
                weight: 1.0,
                interference_steps: 1,
            });
            // Contradiction/update: new value supersedes old.
            let (_, old_value) = memory_fact(idx + 700_001);
            tasks.push(MemoryTask {
                kind: MemoryTaskKind::ContradictionUpdate,
                label: format!("updated {key}"),
                anchor: core.embed(
                    &format!(
                        "fact {key} was {old_value}; update: {key} is now {value}; recall {key} ->"
                    ),
                    &[0.0; 32],
                ),
                target: core.embed(&value, &[0.0; 32]),
                stale: Some(core.embed(&old_value, &[0.0; 32])),
                weight: 1.0,
                interference_steps: 1,
            });
            // Cross-tier trace: Tier 1 trace on the ChimeraState
            // bus, projected up to core dim.
            let mut bus = ChimeraState::new(dim);
            let key32 = pattern_unit(32, 0x5452_4143 ^ (idx as u64));
            let value32 = pattern_unit(32, 0x5641_4c55 ^ (idx as u64).wrapping_mul(31));
            bus.record_trace(&key32, &value32, Tier::One);
            let trace = &bus.traces[0];
            tasks.push(MemoryTask {
                kind: MemoryTaskKind::CrossTierTrace,
                label: format!("cross-tier trace {idx}"),
                anchor: project_up(&trace.key, dim),
                target: project_up(&trace.value, dim),
                stale: None,
                weight: 1.0,
                interference_steps: 0,
            });
        }
        tasks
    };
    MemoryTaskSet {
        search: mk(1_000),
        held_out: mk(101_000),
    }
}

/// Cross-tier trace encode/decode fidelity: mean MSE of
/// `project_down(project_up(v, dim), 32)` vs `v` over the bus's
/// shared traces (0 = lossless round-trip at this dim).
pub fn cross_tier_trace_fidelity(bus: &ChimeraState, dim: usize) -> f32 {
    if bus.traces.is_empty() || dim == 0 {
        return 0.0;
    }
    let mut acc = 0.0f32;
    for trace in &bus.traces {
        for v in [&trace.key, &trace.value] {
            let back = project_down(&project_up(v, dim), v.len());
            acc += v
                .iter()
                .zip(&back)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / v.len().max(1) as f32;
        }
    }
    acc / (bus.traces.len() * 2) as f32
}

/// Full-session objective task list: memory tasks plus the
/// caller's previous verified tasks (curriculum/canary), so a
/// full session optimizes both, not memory alone.
pub fn combined_objective_tasks(
    memory: &[MemoryTask],
    previous: &[VerifiedTask],
) -> Vec<VerifiedTask> {
    let mut out: Vec<VerifiedTask> = memory.iter().map(|t| t.to_verified()).collect();
    out.extend(previous.iter().cloned());
    out
}

// ------------------------------------------------------------------
// Search session
// ------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct EditBudget {
    /// Search evaluations (candidate objective evaluations; the
    /// final canary/regression gate adds at most 4 more).
    pub max_evaluations: usize,
    pub max_time_ms: u64,
    /// Hard cap on the estimated Frobenius edit norm (absolute, not
    /// relative: scale it to the core — a full-size readout alone
    /// has norm ~20). Candidates above it are heavily penalized and
    /// cannot commit.
    pub max_delta_norm: f32,
    pub seed: u64,
    pub population: usize,
    pub generations: usize,
}
impl Default for EditBudget {
    fn default() -> Self {
        EditBudget {
            max_evaluations: 320,
            max_time_ms: 30_000,
            max_delta_norm: 10.0,
            seed: 0x5745_4947_4854, // "WEIGHT"
            population: 16,
            generations: 10,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EditSearchConfig {
    pub budget: EditBudget,
    /// Reasoning preset for objective evaluation. Defaults to Off
    /// (Stanley protocol: pre-memory runs use preset OFF).
    pub preset: ReasoningPreset,
    /// Enable code-scanning edit parameters (pruning rate, ternary
    /// flip rate) in the search vector. Off by default: they scan
    /// every code per candidate, which is the expensive path on a
    /// full-size core. The operators remain available standalone.
    pub allow_code_edits: bool,
    pub use_analytic_seed: bool,
    pub finite_diff_polish: bool,
    /// Absolute task-loss degradation allowed on the regression set.
    pub regression_tolerance: f32,
    /// Minimum absolute canary task-loss improvement to commit.
    pub min_canary_improvement: f32,
    /// Penalty weight on nonzero-code fraction (latency estimate).
    pub latency_penalty: f32,
    /// Penalty weight on edit_norm / base_norm.
    pub edit_norm_penalty: f32,
    pub initial_sigma: f32,
    /// Restrict the search to these Chimera branches only (None =
    /// full session incl. bridge/readout/residual/code edits).
    /// Masked-out parameters are clamped to exactly 0, so a
    /// per-branch session provably edits only that branch.
    pub branch_mask: Option<Vec<ChimeraBranch>>,
}
impl Default for EditSearchConfig {
    fn default() -> Self {
        EditSearchConfig {
            budget: EditBudget::default(),
            preset: ReasoningPreset::Off,
            allow_code_edits: false,
            use_analytic_seed: true,
            finite_diff_polish: true,
            regression_tolerance: 0.01,
            min_canary_improvement: 0.0,
            latency_penalty: 0.001,
            edit_norm_penalty: 0.001,
            initial_sigma: 1.0,
            branch_mask: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EditTraceEntry {
    pub step: usize,
    pub operator: String,
    pub target: String,
    pub magnitude: f32,
    pub objective_before: f32,
    pub objective_after: f32,
    pub seed: u64,
    pub evaluations_used: usize,
}
impl EditTraceEntry {
    pub fn status_line(&self) -> String {
        format!(
            "#{} {} target={} magnitude={:.6} objective {:.6}->{:.6} seed={} evals={}",
            self.step,
            self.operator,
            self.target,
            self.magnitude,
            self.objective_before,
            self.objective_after,
            self.seed,
            self.evaluations_used
        )
    }
}

#[derive(Clone, Debug)]
pub struct EditSessionReport {
    pub committed: bool,
    pub gate_reason: String,
    /// Edited bytes when committed; the original bytes byte-exact
    /// when rolled back.
    pub output_bytes: Vec<u8>,
    /// Exported sparse delta for the committed candidate. Withheld
    /// (`None`) when the gate rolled back, so a rejected edit can
    /// never be applied from the report.
    pub delta_bytes: Option<Vec<u8>>,
    pub snapshot: SnapshotManifest,
    pub search_objective_before: f32,
    pub search_objective_after: f32,
    pub search_task_loss_before: f32,
    pub search_task_loss_after: f32,
    pub canary_before: Option<f32>,
    pub canary_after: Option<f32>,
    pub regression_before: Option<f32>,
    pub regression_after: Option<f32>,
    pub best_params: Vec<(String, f32)>,
    pub edit_norm: f32,
    pub base_norm: f32,
    pub evaluations_used: usize,
    pub generations_run: usize,
    pub elapsed_ms: u64,
    pub resident_bytes_before: usize,
    pub resident_bytes_after: usize,
    pub serialized_len_before: usize,
    pub serialized_len_after: usize,
    pub nonzero_fraction_before: f32,
    pub nonzero_fraction_after: f32,
    pub trace: Vec<EditTraceEntry>,
    /// Branch mask labels for this session (empty = full session).
    pub branches: Vec<String>,
}
impl EditSessionReport {
    pub fn gain(&self) -> f32 {
        self.search_task_loss_before - self.search_task_loss_after
    }
    pub fn status_line(&self) -> String {
        format!(
            "weight-editor committed={} gate='{}' search-loss {:.6}->{:.6} (gain {:.6}, edit-norm {:.4}/{:.4}) canary {:?}->{:?} regression {:?}->{:?} evals={} gens={} elapsed={}ms resident {}->{}B serialized {}->{}B nonzero {:.3}->{:.3}",
            self.committed,
            self.gate_reason,
            self.search_task_loss_before,
            self.search_task_loss_after,
            self.gain(),
            self.edit_norm,
            self.base_norm,
            self.canary_before.map(|v| format!("{v:.6}")),
            self.canary_after.map(|v| format!("{v:.6}")),
            self.regression_before.map(|v| format!("{v:.6}")),
            self.regression_after.map(|v| format!("{v:.6}")),
            self.evaluations_used,
            self.generations_run,
            self.elapsed_ms,
            self.resident_bytes_before,
            self.resident_bytes_after,
            self.serialized_len_before,
            self.serialized_len_after,
            self.nonzero_fraction_before,
            self.nonzero_fraction_after,
        )
    }
    pub fn panel_lines(&self) -> Vec<String> {
        let mut lines = vec![
            "Weight-Space Editor / Maximizer".to_string(),
            self.snapshot.status_line(),
            self.status_line(),
            format!(
                "best edit params: {}",
                self.best_params
                    .iter()
                    .filter(|(_, v)| v.abs() > 1e-6)
                    .map(|(n, v)| format!("{n}={v:.4}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            "objective: caller-supplied verified held-out/canary tasks only (never benchmark suites); gains are measured on those tasks, no new knowledge is created".to_string(),
        ];
        for entry in &self.trace {
            lines.push(entry.status_line());
        }
        lines
    }
}

/// GUI panel summary for a core snapshot before any session.
pub fn weight_editor_panel_lines(core_bytes: &[u8]) -> Result<Vec<String>, String> {
    let manifest = SnapshotManifest::of(core_bytes)?;
    let core = EditableCore::parse(core_bytes)?;
    let mut lines = vec![
        "Weight-Space Editor / Maximizer".to_string(),
        manifest.status_line(),
        format!(
            "editable tensors={} frobenius-norm={:.4} resident={}B (codes; residuals extra)",
            core.tensors.len(),
            core.frobenius_norm(),
            core.resident_bytes()
        ),
    ];
    for role in TensorRole::all() {
        let tensors: Vec<&EditableTensor> =
            core.tensors.iter().filter(|t| t.role == role).collect();
        if tensors.is_empty() {
            continue;
        }
        let codes: usize = tensors.iter().map(|t| t.codes.len()).sum();
        let nz: usize = tensors.iter().map(|t| t.nonzero_codes()).sum();
        lines.push(format!(
            "role {:<14} tensors={:<4} codes={:<9} nonzero={:.3}",
            role.label(),
            tensors.len(),
            codes,
            if codes > 0 {
                nz as f32 / codes as f32
            } else {
                0.0
            }
        ));
    }
    lines.push(
        "search: diagonal CMA-ES-style + analytic readout seed + finite-difference polish; commit only through canary/regression gate, else byte-exact rollback"
            .to_string(),
    );
    for entry in branch_registry(&core) {
        lines.push(entry.status_line());
    }
    lines.push(
        "bounds: optimizes existing weights on supplied verified tasks only; ternary threshold and activation importance are documented proxies; ROSA codebook + branch scalars are stored in KEIMRC2 (KEIMRC1 loads at defaults)"
            .to_string(),
    );
    Ok(lines)
}

// -- Edit parameter vector ------------------------------------------

struct ParamSpec {
    name: &'static str,
    lo: f32,
    hi: f32,
    sigma: f32,
}
const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        name: "bridge_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "bridge_proj_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "readout_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "state_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "liv_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "ttt_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "expert_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "gated_delta_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "titans_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "rma_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "jepa_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "residual_log_scale",
        lo: -0.7,
        hi: 0.7,
        sigma: 0.12,
    },
    ParamSpec {
        name: "router_tilt",
        lo: -1.0,
        hi: 1.0,
        sigma: 0.15,
    },
    ParamSpec {
        name: "readout_lowrank_mag",
        lo: -0.5,
        hi: 0.5,
        sigma: 0.08,
    },
    ParamSpec {
        name: "prune_rate",
        lo: 0.0,
        hi: 0.4,
        sigma: 0.05,
    },
    ParamSpec {
        name: "ternary_rate",
        lo: 0.0,
        hi: 0.1,
        sigma: 0.02,
    },
    // Chimera branch scalar / codebook params (2026-12-25).
    ParamSpec { name: "rosa_add", lo: -0.6, hi: 0.6, sigma: 0.06 },
    ParamSpec { name: "liv_decay_offset", lo: -0.7, hi: 0.7, sigma: 0.08 },
    ParamSpec { name: "ttt_eta_log", lo: -0.7, hi: 0.7, sigma: 0.12 },
    ParamSpec { name: "gated_delta_decay_offset", lo: -0.7, hi: 0.7, sigma: 0.08 },
    ParamSpec { name: "titans_eta_log", lo: -0.7, hi: 0.7, sigma: 0.12 },
    ParamSpec { name: "titans_surprise_offset", lo: -1.5, hi: 1.5, sigma: 0.15 },
    ParamSpec { name: "titans_theta_offset", lo: -1.5, hi: 1.5, sigma: 0.15 },
    ParamSpec { name: "titans_alpha_offset", lo: -0.5, hi: 0.9, sigma: 0.08 },
    ParamSpec { name: "titans_forgetting_offset", lo: -0.5, hi: 1.5, sigma: 0.1 },
    ParamSpec { name: "sulora_gain_log", lo: -0.7, hi: 0.7, sigma: 0.12 },
    ParamSpec { name: "rma_gain_log", lo: -0.7, hi: 0.7, sigma: 0.12 },
    ParamSpec { name: "jepa_gain_log", lo: -0.7, hi: 0.7, sigma: 0.12 },
    ParamSpec { name: "state_gain_log", lo: -0.7, hi: 0.7, sigma: 0.12 },
    ParamSpec { name: "rosa_gain_log", lo: -1.0, hi: 1.0, sigma: 0.15 },
];
const IDX_READOUT: usize = 2;
const IDX_RESIDUAL: usize = 11;
const IDX_ROUTER_TILT: usize = 12;
const IDX_LOWRANK: usize = 13;
const IDX_PRUNE: usize = 14;
const IDX_TERNARY: usize = 15;
const IDX_ROSA_ADD: usize = 16;
const IDX_LIV_DECAY: usize = 17;
const IDX_TTT_ETA: usize = 18;
const IDX_GATED_DECAY: usize = 19;
const IDX_TITANS_ETA: usize = 20;
const IDX_TITANS_SURPRISE: usize = 21;
const IDX_TITANS_THETA: usize = 22;
const IDX_TITANS_ALPHA: usize = 23;
const IDX_TITANS_FORGETTING: usize = 24;
const IDX_SULORA_GAIN: usize = 25;
const IDX_RMA_GAIN: usize = 26;
const IDX_JEPA_GAIN: usize = 27;
const IDX_STATE_GAIN: usize = 28;
const IDX_ROSA_GAIN: usize = 29;

/// Which Chimera branch a search parameter edits (None = bridge /
/// readout / global residual / code edits, full-session only).
fn param_branch(idx: usize) -> Option<ChimeraBranch> {
    Some(match idx {
        3 | IDX_STATE_GAIN => ChimeraBranch::StateMatrix,
        4 | IDX_LIV_DECAY => ChimeraBranch::Liv,
        5 | IDX_TTT_ETA => ChimeraBranch::TttE2e,
        6 | IDX_ROUTER_TILT | IDX_SULORA_GAIN => ChimeraBranch::SuLora,
        IDX_ROSA_ADD | IDX_ROSA_GAIN => ChimeraBranch::Rosa,
        7 | IDX_GATED_DECAY => ChimeraBranch::GatedDeltaNet,
        8 | IDX_TITANS_ETA | IDX_TITANS_SURPRISE | IDX_TITANS_THETA | IDX_TITANS_ALPHA
        | IDX_TITANS_FORGETTING => ChimeraBranch::Titans,
        9 | IDX_RMA_GAIN => ChimeraBranch::Rma,
        10 | IDX_JEPA_GAIN => ChimeraBranch::Jepa,
        _ => return None,
    })
}

fn role_param_index(role: TensorRole) -> Option<usize> {
    Some(match role {
        TensorRole::Bridge => 0,
        TensorRole::BridgeProj => 1,
        TensorRole::Readout => 2,
        TensorRole::StateMatrix => 3,
        TensorRole::Liv => 4,
        TensorRole::Ttt => 5,
        TensorRole::ExpertGate | TensorRole::ExpertUp | TensorRole::ExpertDown => 6,
        TensorRole::GatedDelta => 7,
        TensorRole::TitansW1 | TensorRole::TitansW2 => 8,
        TensorRole::Rma => 9,
        TensorRole::JepaW1 | TensorRole::JepaW2 => 10,
        TensorRole::SuloraRouter => return None, // tilt, not scale
    })
}

fn clamp_params(
    params: &mut [f32],
    allow_code_edits: bool,
    branch_mask: Option<&[ChimeraBranch]>,
) {
    for (idx, (p, spec)) in params.iter_mut().zip(PARAMS).enumerate() {
        *p = p.clamp(spec.lo, spec.hi);
        if !p.is_finite() {
            *p = 0.0;
        }
        if let Some(mask) = branch_mask {
            match param_branch(idx) {
                Some(branch) if mask.contains(&branch) => {}
                _ => *p = 0.0,
            }
        }
    }
    if !allow_code_edits {
        params[IDX_PRUNE] = 0.0;
        params[IDX_TERNARY] = 0.0;
    }
}

/// Reset `working` to `base` (scales/residuals always; codes only
/// when code edits are in play) and apply one parameter vector.
fn apply_params(
    working: &mut EditableCore,
    base: &EditableCore,
    params: &[f32],
    allow_code_edits: bool,
    importance: Option<&[f32]>,
) {
    let residual_factor = params[IDX_RESIDUAL].exp();
    // Reset ROSA codebooks + branch scalars to base, then apply the
    // scalar/codebook parameters (all blocks uniformly; per-block
    // scalar programming is available via set_scalar operators).
    for (codebook, base_codebook) in working.rosa.iter_mut().zip(&base.rosa) {
        codebook.copy_from_slice(base_codebook);
        if params[IDX_ROSA_ADD].abs() > 1e-12 {
            for v in codebook.iter_mut() {
                *v += params[IDX_ROSA_ADD];
            }
        }
    }
    for (scalars, base_scalars) in working.scalars.iter_mut().zip(&base.scalars) {
        let mut sc = *base_scalars;
        sc.liv_decay = (sc.liv_decay + params[IDX_LIV_DECAY]).clamp(0.02, 1.6);
        sc.ttt_eta *= params[IDX_TTT_ETA].exp();
        sc.gated_delta_decay =
            (sc.gated_delta_decay + params[IDX_GATED_DECAY]).clamp(0.02, 1.6);
        sc.titans_eta *= params[IDX_TITANS_ETA].exp();
        sc.titans_surprise += params[IDX_TITANS_SURPRISE];
        sc.titans_theta += params[IDX_TITANS_THETA];
        sc.titans_alpha = (sc.titans_alpha + params[IDX_TITANS_ALPHA]).clamp(-0.9, 0.99);
        sc.titans_forgetting += params[IDX_TITANS_FORGETTING];
        sc.sulora_gain *= params[IDX_SULORA_GAIN].exp();
        sc.rma_gain *= params[IDX_RMA_GAIN].exp();
        sc.jepa_gain *= params[IDX_JEPA_GAIN].exp();
        sc.state_gain *= params[IDX_STATE_GAIN].exp();
        sc.rosa_gain *= params[IDX_ROSA_GAIN].exp();
        *scalars = sc;
    }
    for (t, b) in working.tensors.iter_mut().zip(&base.tensors) {
        t.scale = b.scale;
        t.res_u.copy_from_slice(&b.res_u);
        t.res_v.copy_from_slice(&b.res_v);
        if allow_code_edits {
            t.codes.copy_from_slice(&b.codes);
        }
        let factor = role_param_index(t.role)
            .map(|i| params[i].exp())
            .unwrap_or(1.0);
        if factor != 1.0 {
            t.scale *= factor;
            for v in t.res_u.iter_mut() {
                *v *= factor;
            }
        }
        if residual_factor != 1.0 {
            for v in t.res_u.iter_mut() {
                *v *= residual_factor;
            }
        }
    }
    if params[IDX_ROUTER_TILT].abs() > 1e-9 {
        let _ = working.router_tilt(None, params[IDX_ROUTER_TILT], importance);
    }
    if params[IDX_LOWRANK].abs() > 1e-9 {
        let dim = working.config.dim;
        let u: Vec<f32> = match importance {
            Some(v) if v.len() == dim => {
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                v.iter().map(|x| x / n).collect()
            }
            _ => pattern_unit(dim, 0x4c4f_5752),
        };
        let v = pattern_unit(dim, 0x4c4f_5756);
        let _ = working.add_low_rank_delta("readout", &u, &v, params[IDX_LOWRANK]);
    }
    if allow_code_edits {
        if params[IDX_PRUNE] > 0.001 {
            let _ = working.prune(params[IDX_PRUNE], importance);
        }
        if params[IDX_TERNARY] > 0.001 {
            let _ = working.ternary_tune(params[IDX_TERNARY], TernaryMode::Both, 262_144);
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        // Box-Muller.
        let u1 = self.uniform().max(1e-9);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Run one edit session: snapshot, search (diagonal CMA-ES-style +
/// analytic seed + finite-difference polish) against `search_tasks`,
/// then the canary/regression consolidation gate. Commits the edited
/// bytes only through the gate; otherwise returns the original bytes
/// byte-exact. Deterministic given the budget seed (wall-clock only
/// stops search early; it never enters the objective).
pub fn run_edit_session(
    base_bytes: &[u8],
    search_tasks: &[VerifiedTask],
    canary_tasks: &[VerifiedTask],
    regression_tasks: &[VerifiedTask],
    config: &EditSearchConfig,
) -> Result<EditSessionReport, String> {
    let t0 = Instant::now();
    if search_tasks.is_empty() {
        return Err("weight editor: session needs search tasks".into());
    }
    let budget = config.budget;
    if budget.population < 2 || budget.generations == 0 || budget.max_evaluations == 0 {
        return Err("weight editor: budget population/generations/evaluations too small".into());
    }
    if !budget.max_delta_norm.is_finite() || budget.max_delta_norm <= 0.0 {
        return Err("weight editor: max_delta_norm must be positive and finite".into());
    }
    // Gate thresholds must be finite and non-negative: NaN would
    // make every gate comparison false and silently commit, and
    // +inf tolerance/improvement would disable the gate.
    for (name, value) in [
        ("min_canary_improvement", config.min_canary_improvement),
        ("regression_tolerance", config.regression_tolerance),
        ("latency_penalty", config.latency_penalty),
        ("edit_norm_penalty", config.edit_norm_penalty),
        ("initial_sigma", config.initial_sigma),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(format!(
                "weight editor: {name} must be finite and >= 0"
            ));
        }
    }
    let snapshot = SnapshotManifest::of(base_bytes)?;
    let base = EditableCore::parse(base_bytes)?;
    for task in search_tasks
        .iter()
        .chain(canary_tasks)
        .chain(regression_tasks)
    {
        task.validate(base.config.dim)?;
    }
    let base_norm = base.frobenius_norm().max(1e-9);
    let base_nz_fraction = base.nonzero_fraction();
    let importance = activation_importance(base_bytes, search_tasks, &[], config.preset).ok();
    let mut working = base.clone();
    let mut trace: Vec<EditTraceEntry> = Vec::new();
    let mut step = 0usize;
    let mut evaluations = 0usize;
    // Reserve the gate evaluations inside the budget so
    // evaluations_used (which counts them) stays within it.
    let gate_evals = (if canary_tasks.is_empty() { 0 } else { 2 })
        + (if regression_tasks.is_empty() { 0 } else { 2 });
    let search_eval_budget = budget
        .max_evaluations
        .saturating_sub(gate_evals)
        .max(1);
    let over_time = |t0: &Instant| t0.elapsed().as_millis() as u64 >= budget.max_time_ms;

    // Candidate evaluator: apply params, serialize, load, score.
    // Returns (total objective incl. penalties, task loss, edit norm).
    let evaluate = |working: &mut EditableCore,
                    params: &[f32],
                    evaluations: &mut usize|
     -> Result<(f32, f32, f32), String> {
        apply_params(
            working,
            &base,
            params,
            config.allow_code_edits,
            importance.as_deref(),
        );
        let bytes = working.to_bytes();
        let core = ReasoningCore::from_bytes(&bytes)?;
        let ev = eval_core_on_tasks(&core, search_tasks, config.preset, false);
        *evaluations += 1;
        let edit_norm = working.edit_norm_from(&base, config.allow_code_edits);
        let nz = if config.allow_code_edits {
            working.nonzero_fraction()
        } else {
            base_nz_fraction
        };
        let mut total = ev.task_loss
            + config.latency_penalty * nz
            + config.edit_norm_penalty * (edit_norm / base_norm);
        if edit_norm > budget.max_delta_norm {
            total += 10.0 + (edit_norm - budget.max_delta_norm);
        }
        Ok((total, ev.task_loss, edit_norm))
    };

    let zero = vec![0.0f32; PARAMS.len()];
    let (base_total, base_loss, _) = evaluate(&mut working, &zero, &mut evaluations)?;
    trace.push(EditTraceEntry {
        step,
        operator: "snapshot".into(),
        target: snapshot.status_line(),
        magnitude: 0.0,
        objective_before: base_total,
        objective_after: base_total,
        seed: budget.seed,
        evaluations_used: evaluations,
    });
    step += 1;

    let mut best_params = zero.clone();
    let mut best_total = base_total;
    let mut best_loss = base_loss;
    let mut best_edit_norm = 0.0f32;

    // Analytic readout-scale seed candidate.
    let mut analytic_params: Option<Vec<f32>> = None;
    if config.use_analytic_seed && config.branch_mask.is_none() {
        if let Some(s) = analytic_readout_scale(base_bytes, search_tasks, config.preset)? {
            let mut p = zero.clone();
            p[IDX_READOUT] = s.ln();
            clamp_params(&mut p, config.allow_code_edits, config.branch_mask.as_deref());
            analytic_params = Some(p);
        }
    }

    // Diagonal CMA-ES-style search.
    let dim = PARAMS.len();
    let mut mean = zero.clone();
    let mut diag = vec![1.0f32; dim];
    let mut sigma = config.initial_sigma.clamp(0.05, 4.0);
    let mut rng = Rng(budget.seed | 1);
    // Clamp before any population-sized allocation.
    let pop = budget.population.min(4096);
    let mu = (pop / 2).max(1);
    let weights: Vec<f32> = {
        let raw: Vec<f32> = (0..mu)
            .map(|i| ((mu as f32 + 0.5).ln() - (i as f32 + 1.0).ln()).max(0.01))
            .collect();
        let sum: f32 = raw.iter().sum();
        raw.iter().map(|w| w / sum).collect()
    };
    let mut generations_run = 0usize;
    'generations: for gen in 0..budget.generations {
        if evaluations >= search_eval_budget || over_time(&t0) {
            break;
        }
        let mut candidates: Vec<(f32, f32, f32, Vec<f32>)> = Vec::with_capacity(pop);
        for i in 0..pop {
            if evaluations >= search_eval_budget || over_time(&t0) {
                break;
            }
            let mut params = if gen == 0 && i == 0 {
                zero.clone()
            } else if gen == 0 && i == 1 {
                match &analytic_params {
                    Some(p) => p.clone(),
                    None => mean.clone(),
                }
            } else {
                (0..dim)
                    .map(|j| mean[j] + sigma * PARAMS[j].sigma * diag[j] * rng.normal())
                    .collect()
            };
            clamp_params(&mut params, config.allow_code_edits, config.branch_mask.as_deref());
            let (total, loss, edit_norm) = evaluate(&mut working, &params, &mut evaluations)?;
            if total < best_total {
                best_total = total;
                best_loss = loss;
                best_edit_norm = edit_norm;
                best_params = params.clone();
            }
            candidates.push((total, loss, edit_norm, params));
        }
        if candidates.is_empty() {
            break 'generations;
        }
        generations_run += 1;
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let gen_best = candidates[0].0;
        trace.push(EditTraceEntry {
            step,
            operator: if gen == 0 && analytic_params.is_some() {
                "cma_diagonal+analytic_seed".into()
            } else {
                "cma_diagonal".into()
            },
            target: format!("generation {gen} population {}", candidates.len()),
            magnitude: sigma,
            objective_before: base_total,
            objective_after: gen_best,
            seed: budget.seed,
            evaluations_used: evaluations,
        });
        step += 1;
        // Weighted recombination + diagonal variance / sigma adaptation.
        let selected = &candidates[..mu.min(candidates.len())];
        let old_mean = mean.clone();
        for j in 0..dim {
            mean[j] = selected.iter().zip(&weights).map(|(c, w)| w * c.3[j]).sum();
        }
        clamp_params(&mut mean, config.allow_code_edits, config.branch_mask.as_deref());
        let mut shift_norm_sq = 0.0f32;
        for j in 0..dim {
            let denom = (sigma * PARAMS[j].sigma * diag[j]).max(1e-9);
            let z = (mean[j] - old_mean[j]) / denom;
            shift_norm_sq += z * z;
            diag[j] = (diag[j] * (0.1 * (z * z - 1.0)).exp()).clamp(0.2, 5.0);
        }
        let shift_norm = shift_norm_sq.sqrt();
        sigma = (sigma * (0.1 * (shift_norm / (dim as f32).sqrt() - 1.0)).exp()).clamp(0.05, 3.0);
    }

    // Finite-difference coordinate polish on scale/tilt/low-rank
    // parameters (honestly labelled: finite differences through
    // reason(), not analytic backprop).
    if config.finite_diff_polish {
        for _round in 0..2 {
            let mut improved = false;
            for j in 0..PARAMS.len() {
                if j == IDX_PRUNE || j == IDX_TERNARY {
                    continue;
                }
                if let Some(mask) = &config.branch_mask {
                    match param_branch(j) {
                        Some(branch) if mask.contains(&branch) => {}
                        _ => continue,
                    }
                }
                if evaluations >= search_eval_budget || over_time(&t0) {
                    break;
                }
                let h = PARAMS[j].sigma * 0.5;
                for sign in [1.0f32, -1.0] {
                    if evaluations >= search_eval_budget || over_time(&t0) {
                        break;
                    }
                    let mut params = best_params.clone();
                    params[j] += sign * h;
                    clamp_params(&mut params, config.allow_code_edits, config.branch_mask.as_deref());
                    if params == best_params {
                        continue;
                    }
                    let (total, loss, edit_norm) =
                        evaluate(&mut working, &params, &mut evaluations)?;
                    if total < best_total - 1e-9 {
                        trace.push(EditTraceEntry {
                            step,
                            operator: "finite_diff_polish".into(),
                            target: PARAMS[j].name.into(),
                            magnitude: sign * h,
                            objective_before: best_total,
                            objective_after: total,
                            seed: budget.seed,
                            evaluations_used: evaluations,
                        });
                        step += 1;
                        best_total = total;
                        best_loss = loss;
                        best_edit_norm = edit_norm;
                        best_params = params;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    // Materialize the best candidate and run the consolidation gate.
    apply_params(
        &mut working,
        &base,
        &best_params,
        config.allow_code_edits,
        importance.as_deref(),
    );
    let candidate_bytes = working.to_bytes();
    let candidate_edit_norm = working.edit_norm_from(&base, config.allow_code_edits);
    let _ = best_edit_norm;
    let delta_bytes = if candidate_bytes != base.to_bytes() {
        export_delta(base_bytes, &working).ok()
    } else {
        None
    };
    let mut gate_eval = |bytes: &[u8],
                         tasks: &[VerifiedTask],
                         evaluations: &mut usize|
     -> Result<Option<f32>, String> {
        if tasks.is_empty() {
            return Ok(None);
        }
        *evaluations += 1;
        Ok(Some(evaluate_objective(bytes, tasks, config.preset)?.task_loss))
    };
    let canary_before = gate_eval(base_bytes, canary_tasks, &mut evaluations)?;
    let canary_after = gate_eval(&candidate_bytes, canary_tasks, &mut evaluations)?;
    let regression_before = gate_eval(base_bytes, regression_tasks, &mut evaluations)?;
    let regression_after = gate_eval(&candidate_bytes, regression_tasks, &mut evaluations)?;

    let resident_after = working.resident_bytes();
    let mut reasons: Vec<String> = Vec::new();
    if candidate_bytes == base.to_bytes() {
        reasons.push("candidate identical to base (no edit found)".into());
    }
    if candidate_edit_norm > budget.max_delta_norm {
        reasons.push(format!(
            "edit norm {candidate_edit_norm:.4} exceeds max_delta_norm {:.4}",
            budget.max_delta_norm
        ));
    }
    if resident_after != base.resident_bytes()
        || candidate_bytes.len() != base.to_bytes().len()
    {
        reasons.push("resident/serialized size changed".into());
    }
    for (name, value) in [
        ("canary_before", canary_before),
        ("canary_after", canary_after),
        ("regression_before", regression_before),
        ("regression_after", regression_after),
        ("search_loss_before", Some(base_loss)),
        ("search_loss_after", Some(best_loss)),
        ("edit_norm", Some(candidate_edit_norm)),
    ] {
        if let Some(v) = value {
            if !v.is_finite() {
                reasons.push(format!("{name} loss/value is non-finite ({v}); gate fails closed"));
            }
        }
    }
    match (canary_before, canary_after) {
        (Some(b), Some(a)) => {
            if a >= b - config.min_canary_improvement {
                reasons.push(format!(
                    "canary did not improve ({b:.6} -> {a:.6}, need > {:.6} improvement)",
                    config.min_canary_improvement
                ));
            }
        }
        _ => {
            if best_loss >= base_loss {
                reasons.push("no canary set and search loss did not improve".into());
            }
        }
    }
    if let (Some(b), Some(a)) = (regression_before, regression_after) {
        if a > b + config.regression_tolerance {
            reasons.push(format!(
                "regression set degraded ({b:.6} -> {a:.6}, tolerance {:.6})",
                config.regression_tolerance
            ));
        }
    }
    let committed = reasons.is_empty();
    let gate_reason = if committed {
        // Honest label: never claim a canary/regression check that
        // did not run because its set was empty.
        let canary_part = if canary_before.is_some() {
            "canary improved"
        } else {
            "no canary set (canary not evaluated; search loss improved)"
        };
        let regression_part = if regression_before.is_some() {
            "regression within tolerance"
        } else {
            "no regression set (regression not evaluated)"
        };
        format!(
            "{canary_part}, {regression_part}, edit norm and resident size within bounds"
        )
    } else {
        reasons.join("; ")
    };
    trace.push(EditTraceEntry {
        step,
        operator: if committed {
            "gate_commit"
        } else {
            "gate_rollback"
        }
        .into(),
        target: gate_reason.clone(),
        magnitude: candidate_edit_norm,
        objective_before: base_total,
        objective_after: best_total,
        seed: budget.seed,
        evaluations_used: evaluations,
    });
    let output_bytes = if committed {
        candidate_bytes.clone()
    } else {
        base_bytes.to_vec()
    };
    Ok(EditSessionReport {
        committed,
        gate_reason,
        output_bytes,
        // Withhold the delta on rollback: a rejected candidate must
        // not be applicable from the report.
        delta_bytes: if committed { delta_bytes } else { None },
        snapshot,
        search_objective_before: base_total,
        search_objective_after: best_total,
        search_task_loss_before: base_loss,
        search_task_loss_after: best_loss,
        canary_before,
        canary_after,
        regression_before,
        regression_after,
        best_params: PARAMS
            .iter()
            .zip(&best_params)
            .map(|(spec, v)| (spec.name.to_string(), *v))
            .collect(),
        edit_norm: candidate_edit_norm,
        base_norm,
        evaluations_used: evaluations,
        generations_run,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        resident_bytes_before: base.resident_bytes(),
        resident_bytes_after: resident_after,
        serialized_len_before: base_bytes.len(),
        serialized_len_after: candidate_bytes.len(),
        nonzero_fraction_before: base_nz_fraction,
        nonzero_fraction_after: working.nonzero_fraction(),
        trace,
        branches: config
            .branch_mask
            .as_ref()
            .map(|mask| mask.iter().map(|b| b.label().to_string()).collect())
            .unwrap_or_default(),
    })
}


// ------------------------------------------------------------------
// Per-branch edit sessions
// ------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BranchSessionResult {
    pub branch: ChimeraBranch,
    pub committed: bool,
    pub gate_reason: String,
    /// Search task-loss gain (before - after; positive = better).
    pub gain: f32,
    pub canary_before: Option<f32>,
    pub canary_after: Option<f32>,
    pub edit_norm: f32,
    pub evaluations_used: usize,
    /// Committed bytes, or the original base bytes byte-exact when
    /// this branch's edits hurt / did not help (rolled back).
    pub output_bytes: Vec<u8>,
    pub report: EditSessionReport,
}
impl BranchSessionResult {
    pub fn status_line(&self) -> String {
        format!(
            "branch {:<16} {} gain={:+.6} canary {:?}->{:?} edit-norm={:.4} evals={} gate='{}'",
            self.branch.label(),
            if self.committed { "COMMITTED" } else { "ROLLED-BACK" },
            self.gain,
            self.canary_before.map(|v| format!("{v:.6}")),
            self.canary_after.map(|v| format!("{v:.6}")),
            self.edit_norm,
            self.evaluations_used,
            self.gate_reason
        )
    }
}

/// Run one edit session per Chimera branch, each restricted to
/// that branch (`branch_mask`) and each starting independently
/// from the same base bytes (attribution-clean: gains are per
/// branch, not composed). A branch whose best candidate hurts the
/// canary/regression gate is rolled back byte-exact and reported
/// as such. Deterministic given `config.budget.seed` (per-branch
/// seed offset by branch index).
pub fn run_branch_sessions(
    base_bytes: &[u8],
    search_tasks: &[VerifiedTask],
    canary_tasks: &[VerifiedTask],
    regression_tasks: &[VerifiedTask],
    config: &EditSearchConfig,
) -> Result<Vec<BranchSessionResult>, String> {
    let mut results = Vec::new();
    for (i, branch) in ChimeraBranch::all().into_iter().enumerate() {
        let mut branch_config = config.clone();
        branch_config.branch_mask = Some(vec![branch]);
        branch_config.budget.seed = config.budget.seed.wrapping_add(i as u64 * 0x9e37);
        // The analytic readout seed is a readout edit; branch
        // sessions must not use it.
        branch_config.use_analytic_seed = false;
        let report = run_edit_session(
            base_bytes,
            search_tasks,
            canary_tasks,
            regression_tasks,
            &branch_config,
        )?;
        results.push(BranchSessionResult {
            branch,
            committed: report.committed,
            gate_reason: report.gate_reason.clone(),
            gain: report.gain(),
            canary_before: report.canary_before,
            canary_after: report.canary_after,
            edit_norm: report.edit_norm,
            evaluations_used: report.evaluations_used,
            output_bytes: report.output_bytes.clone(),
            report,
        });
    }
    Ok(results)
}

/// Per-branch table lines (branch, gain, edit norm, verdict).
pub fn branch_session_table(results: &[BranchSessionResult]) -> Vec<String> {
    let mut lines = vec![
        "per-branch edit sessions (independent, same base; gain = search task-loss before-after)"
            .to_string(),
    ];
    for result in results {
        lines.push(result.status_line());
    }
    lines
}

// ------------------------------------------------------------------
// Main-stack adapters (TitansMemory / TierWeights)
// ------------------------------------------------------------------
//
// The reasoning-core registry above does not cover the main
// Chimera Layers' weights. These adapters cover the parts with a
// clean public surface; the remainder is documented in the module
// header (no flat accessor for main-stack State/LIV/TTT/SuLoRA/
// ROSA/Gated-DeltaNet weights, private Titans gate layout).

/// Scale the main-stack weights for one branch inside a
/// [`TierWeights`] value (apply it back with `apply_tier1` /
/// `apply_tier2`). Titans: Tier 1 dense w1/w2 or stored residual +
/// outer. RMA: stored RMA params. JEPA: online predictor params.
/// Other branches return an error naming the missing accessor —
/// they are not silently skipped.
pub fn scale_tier_weights(
    weights: &mut TierWeights,
    branch: ChimeraBranch,
    factor: f32,
) -> Result<EditRecord, String> {
    check_factor(factor, "scale_tier_weights")?;
    let mut scaled = 0usize;
    let mut scale_vec = |v: &mut [f32]| {
        for x in v.iter_mut() {
            *x *= factor;
        }
        scaled += v.len();
    };
    match weights {
        TierWeights::Tier1Dense { w1, w2, .. } => {
            if branch != ChimeraBranch::Titans {
                return Err(format!(
                    "weight editor: Tier1Dense holds only Titans w1/w2, not {}",
                    branch.label()
                ));
            }
            scale_vec(w1);
            scale_vec(w2);
        }
        TierWeights::Tier1StoredResidual {
            titans_residual,
            titans_outer,
            rma_params,
            jepa_online,
            ..
        } => match branch {
            ChimeraBranch::Titans => {
                scale_vec(titans_residual);
                scale_vec(titans_outer);
            }
            ChimeraBranch::Rma => {
                if rma_params.is_empty() {
                    return Err("weight editor: TierWeights carries no RMA params".into());
                }
                scale_vec(rma_params);
            }
            ChimeraBranch::Jepa => match jepa_online {
                Some(params) => scale_vec(params),
                None => {
                    return Err("weight editor: TierWeights carries no JEPA online params".into())
                }
            },
            other => {
                return Err(format!(
                    "weight editor: no flat main-stack accessor for {} weights (only Titans/RMA/JEPA are exposed via TierWeights; see module docs)",
                    other.label()
                ));
            }
        },
        TierWeights::Tier2ExternalApi { .. } | TierWeights::Tier3External { .. } => {
            return Err(
                "weight editor: external tiers carry no Chimera-side weights to edit".into(),
            );
        }
    }
    Ok(EditRecord {
        operator: "scale_tier_weights".into(),
        target: branch.label().into(),
        magnitude: factor,
        detail: format!("values-scaled={scaled}"),
    })
}

#[derive(Clone, Copy, Debug)]
pub struct TitansEditConfig {
    pub max_evaluations: usize,
    pub seed: u64,
    /// Max present-write repetitions of the search pairs.
    pub max_present_reps: usize,
}
impl Default for TitansEditConfig {
    fn default() -> Self {
        TitansEditConfig {
            max_evaluations: 64,
            seed: 0x5449_5441_4e53, // "TITANS"
            max_present_reps: 3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TitansEditReport {
    pub committed: bool,
    pub gate_reason: String,
    pub search_loss_before: f32,
    pub search_loss_after: f32,
    pub held_out_loss_before: f32,
    pub held_out_loss_after: f32,
    pub outer_scale: f32,
    pub memory_scale: f32,
    pub present_reps: usize,
    pub edit_norm: f32,
    pub evaluations_used: usize,
    pub writes_before: u64,
    pub writes_after: u64,
}
impl TitansEditReport {
    pub fn status_line(&self) -> String {
        format!(
            "titans-edit committed={} gate='{}' search-loss {:.6}->{:.6} held-out {:.6}->{:.6} outer-scale={:.4} memory-scale={:.4} present-reps={} edit-norm={:.4} evals={} writes {}->{}",
            self.committed,
            self.gate_reason,
            self.search_loss_before,
            self.search_loss_after,
            self.held_out_loss_before,
            self.held_out_loss_after,
            self.outer_scale,
            self.memory_scale,
            self.present_reps,
            self.edit_norm,
            self.evaluations_used,
            self.writes_before,
            self.writes_after
        )
    }
}

/// Program a main-stack [`TitansMemory`] by weight-space search:
/// candidates scale the outer params (q/k/v/gates/persistent/
/// MAG/MAC — layout private, so whole-outer scaling) and/or the
/// online memory block, then present-write the search pairs
/// `reps` times. Objective = associative loss on the search pairs
/// after presenting. Gate = associative loss of the programmed
/// candidate on held-out pairs **without presenting them**: held-out
/// pairs are never written anywhere (not even a throwaway clone),
/// so the gate measures generalization of the search programming,
/// not recall-after-writing-the-answer. (Presenting held-out pairs
/// before scoring, as an earlier version did, made the gate pass
/// for any candidate that merely writes well, and compared a
/// presented held-out loss against an unpresented baseline.)
/// Commits only if both search and held-out loss improve;
/// otherwise `mem` is left exactly as found (rollback by
/// construction: candidates are clones).
pub fn edit_titans_memory(
    mem: &mut TitansMemory,
    search_pairs: &[(Vec<f32>, Vec<f32>)],
    held_out_pairs: &[(Vec<f32>, Vec<f32>)],
    config: &TitansEditConfig,
) -> Result<TitansEditReport, String> {
    if search_pairs.is_empty() || held_out_pairs.is_empty() {
        return Err("weight editor: titans edit needs search and held-out pairs".into());
    }
    let dim = mem.config().dim;
    for (k, v) in search_pairs.iter().chain(held_out_pairs) {
        if k.len() != dim || v.len() != dim || k.iter().chain(v).any(|x| !x.is_finite()) {
            return Err("weight editor: titans pair dim/finiteness invalid".into());
        }
    }
    let writes_before = mem.writes();
    let eval_candidate = |base: &TitansMemory,
                          outer_scale: f32,
                          memory_scale: f32,
                          reps: usize,
                          pairs: &[(Vec<f32>, Vec<f32>)]|
     -> Result<(TitansMemory, f32), String> {
        let mut cand = base.clone();
        if outer_scale != 1.0 {
            let outer: Vec<f32> = cand
                .outer_params()
                .iter()
                .map(|x| x * outer_scale)
                .collect();
            cand.set_outer_params(&outer)?;
        }
        if memory_scale != 1.0 {
            let block: Vec<f32> = cand
                .online_memory_params()
                .iter()
                .map(|x| x * memory_scale)
                .collect();
            let momentum = cand.momentum();
            cand.set_online_state(
                &block,
                &momentum,
                cand.surprise_ema(),
                cand.writes(),
                cand.seen(),
            )?;
        }
        for _ in 0..reps {
            for (k, v) in pairs {
                cand.present(k, v);
            }
        }
        let loss = pairs.iter().map(|(k, v)| cand.loss(k, v)).sum::<f32>()
            / pairs.len() as f32;
        Ok((cand, loss))
    };
    let mut evaluations = 0usize;
    let (_, search_before) = eval_candidate(mem, 1.0, 1.0, 0, search_pairs)?;
    let (_, held_before) = eval_candidate(mem, 1.0, 1.0, 0, held_out_pairs)?;
    evaluations += 2;
    // Deterministic candidate search (seeded, bounded).
    let mut rng = Rng(config.seed | 1);
    let mut best: Option<(f32, f32, f32, usize, TitansMemory)> = None;
    let max_reps = config.max_present_reps.min(8);
    while evaluations < config.max_evaluations.max(3) {
        let (outer_scale, memory_scale, reps) = if evaluations == 2 {
            (1.0, 1.0, 1.min(max_reps))
        } else {
            (
                (rng.normal() * 0.25).exp().clamp(0.3, 3.0),
                (rng.normal() * 0.25).exp().clamp(0.3, 3.0),
                (rng.next_u64() as usize) % (max_reps + 1),
            )
        };
        let (cand, loss) =
            eval_candidate(mem, outer_scale, memory_scale, reps, search_pairs)?;
        evaluations += 1;
        if best.as_ref().map(|b| loss < b.0).unwrap_or(true) {
            best = Some((loss, outer_scale, memory_scale, reps, cand));
        }
    }
    let (search_after, outer_scale, memory_scale, reps, cand) =
        best.ok_or("weight editor: titans edit found no candidate")?;
    // Gate on held-out: score the search-programmed candidate
    // directly. Held-out pairs are never presented — presenting
    // them before scoring would leak the answers into the gate.
    let held_after = held_out_pairs
        .iter()
        .map(|(k, v)| cand.loss(k, v))
        .sum::<f32>()
        / held_out_pairs.len() as f32;
    evaluations += 1;
    let base_params = mem.params_flat();
    let cand_params = cand.params_flat();
    let edit_norm = base_params
        .iter()
        .zip(&cand_params)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    let committed = held_after < held_before && search_after < search_before;
    let gate_reason = if committed {
        "held-out associative loss improved without presenting held-out pairs; committing programmed memory".to_string()
    } else {
        format!(
            "held-out/search loss did not both improve (search {search_before:.6}->{search_after:.6}, held-out {held_before:.6}->{held_after:.6}); rolled back"
        )
    };
    if committed {
        *mem = cand;
    }
    Ok(TitansEditReport {
        committed,
        gate_reason,
        search_loss_before: search_before,
        search_loss_after: search_after,
        held_out_loss_before: held_before,
        held_out_loss_after: held_after,
        outer_scale,
        memory_scale,
        present_reps: reps,
        edit_norm,
        evaluations_used: evaluations,
        writes_before,
        writes_after: mem.writes(),
    })
}

// ------------------------------------------------------------------
// Tests: measured evidence on tiny configs, verified tasks only
// ------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning_core::synthetic_curriculum;

    fn small_config() -> ReasoningConfig {
        ReasoningConfig {
            dim: 32,
            blocks: 1,
            experts: 4,
            top_k: 2,
            expert_hidden: 8,
            jepa_hidden: 48,
            titans_hidden: 16,
            rma_width: 16,
            bridge_vocab: 128,
            residual_rank: 2,
        }
    }

    /// Tasks whose target is `factor` x the base core's reason()
    /// latent: a readout-scale edit provably helps (scaling readout
    /// scale + residual scales the whole readout output exactly).
    fn aligned_tasks(
        core: &ReasoningCore,
        factor: f32,
        n: usize,
        offset: usize,
    ) -> Vec<VerifiedTask> {
        (0..n)
            .map(|i| {
                let text = format!(
                    "verified task {} add {} and {} state {}",
                    i + offset,
                    (i * 7 + offset) % 40 + 2,
                    (i * 11 + offset * 3) % 30 + 1,
                    (i * 5 + offset) % 9
                );
                let anchor = core.embed(&text, &[0.0; 32]);
                let base = core.reason(&anchor, ReasoningPreset::Off, None, &[]);
                let target: Vec<f32> = base.latent.iter().map(|v| v * factor).collect();
                VerifiedTask::latent(&text, anchor, target)
            })
            .collect()
    }

    fn session_config(
        population: usize,
        generations: usize,
        max_evaluations: usize,
    ) -> EditSearchConfig {
        EditSearchConfig {
            budget: EditBudget {
                max_evaluations,
                max_time_ms: 120_000,
                max_delta_norm: 50.0,
                seed: 42,
                population,
                generations,
            },
            ..Default::default()
        }
    }

    #[test]
    fn parse_roundtrip_byte_exact_and_corruption_fails_closed() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        let editable = EditableCore::parse(&bytes).unwrap();
        assert_eq!(
            editable.to_bytes(),
            bytes,
            "unedited round-trip must be byte-exact"
        );
        // Order/naming spot checks against the verified layout.
        assert_eq!(editable.tensors[0].name, "bridge");
        assert_eq!(editable.tensors[1].name, "bridge_proj");
        assert_eq!(editable.tensors[2].name, "readout");
        assert_eq!(editable.tensors[3].name, "block0.state_matrix");
        assert_eq!(editable.tensors[6].name, "block0.sulora_router");
        assert!(editable.tensor("block0.expert3.down").is_some());
        assert_eq!(editable.resident_bytes(), core.resident_bytes());
        let manifest = SnapshotManifest::of(&bytes).unwrap();
        assert!(manifest.matches(&bytes));
        eprintln!("{}", manifest.status_line());
        for line in weight_editor_panel_lines(&bytes).unwrap() {
            eprintln!("{line}");
        }
        // Corruption, truncation, bad magic, trailing bytes: fail closed.
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 10] ^= 0xff;
        assert!(EditableCore::parse(&bad).is_err());
        assert!(EditableCore::parse(&bytes[..bytes.len() - 20]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        // Fix CRC so only the magic is wrong.
        let crc = crate::session_state::crc32(&bad_magic[..n - 4]);
        bad_magic[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert!(EditableCore::parse(&bad_magic).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(EditableCore::parse(&trailing).is_err());
    }

    #[test]
    fn operators_scale_router_lowrank_and_retune() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        let mut editable = EditableCore::parse(&bytes).unwrap();
        let anchor = core.embed("operator probe", &[0.0; 32]);
        let base_latent = core.reason(&anchor, ReasoningPreset::Off, None, &[]).latent;
        // Readout total scale x1.5 scales the reason latent exactly.
        editable.scale_role(TensorRole::Readout, 1.5, 1.0).unwrap();
        let scaled = ReasoningCore::from_bytes(&editable.to_bytes()).unwrap();
        let out = scaled.reason(&anchor, ReasoningPreset::Off, None, &[]);
        for (a, b) in out.latent.iter().zip(&base_latent) {
            assert!(
                (a - 1.5 * b).abs() < 1e-5,
                "readout scale must be exact: {a} vs {}",
                1.5 * b
            );
        }
        // Layer + expert scaling apply and stay loadable.
        editable.scale_layer(0, 1.1).unwrap();
        editable.scale_expert(Some(0), 2, 0.9).unwrap();
        editable.scale_expert(None, 1, 1.05).unwrap();
        assert!(editable.scale_layer(99, 1.0).is_err());
        assert!(editable.scale_role(TensorRole::Liv, f32::NAN, 1.0).is_err());
        // Router tilt changes router residuals (uniform scale cannot
        // change top-k; tilt is the meaningful operator).
        let router_before = editable
            .tensor("block0.sulora_router")
            .unwrap()
            .res_u
            .clone();
        let rec = editable.router_tilt(None, 0.4, None).unwrap();
        let router_after = &editable.tensor("block0.sulora_router").unwrap().res_u;
        assert_ne!(router_before, *router_after);
        eprintln!("{}", rec.status_line());
        // Low-rank delta: effective entries move by coeff*u_i*v_j on
        // the replaced component (initial residual product is zero
        // because res_u starts at zero, so this is exact here).
        let mut fresh = EditableCore::parse(&bytes).unwrap();
        let u = pattern_unit(32, 7);
        let v = pattern_unit(32, 9);
        let before = fresh.tensor("readout").unwrap().effective_entry(3, 5);
        let rec = fresh.add_low_rank_delta("readout", &u, &v, 0.3).unwrap();
        let after = fresh.tensor("readout").unwrap().effective_entry(3, 5);
        assert!((after - before - 0.3 * u[3] * v[5]).abs() < 1e-6);
        eprintln!("{}", rec.status_line());
        assert!(fresh
            .add_low_rank_delta("readout", &[1.0; 4], &v, 0.1)
            .is_err());
        // Scale retune after a low-rank delta stays finite/bounded.
        let (old, new) = fresh.retune_scale("readout", 4096).unwrap();
        assert!(new.is_finite() && new > 0.0);
        eprintln!("retune readout scale {old:.6} -> {new:.6}");
        // Fold residual into codes: residual zeroed, error bounded.
        let (changed, max_err) = fresh
            .tensor_mut("readout")
            .unwrap()
            .fold_residual_into_codes();
        assert_eq!(fresh.tensor("readout").unwrap().residual_norm(), 0.0);
        eprintln!("fold readout: codes changed={changed} max requant error={max_err:.6}");
        ReasoningCore::from_bytes(&fresh.to_bytes()).unwrap();
    }

    #[test]
    fn pruning_sparsity_and_ternary_tuning_measured() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        let mut editable = EditableCore::parse(&bytes).unwrap();
        // Give readout a real residual so ternary threshold proxy has
        // entries crossing the half-scale band.
        let u = pattern_unit(32, 21);
        let v = pattern_unit(32, 23);
        editable.add_low_rank_delta("readout", &u, &v, 2.0).unwrap();
        editable
            .add_low_rank_delta("bridge_proj", &u, &v, 2.0)
            .unwrap();
        let trep = editable
            .ternary_tune(0.5, TernaryMode::Both, 1_000_000)
            .unwrap();
        eprintln!("{}", trep.status_line());
        assert!(
            trep.promoted + trep.demoted > 0,
            "ternary flips must occur: {trep:?}"
        );
        ReasoningCore::from_bytes(&editable.to_bytes()).unwrap();
        // Pruning with activation importance protection.
        let tasks = aligned_tasks(&core, 1.0, 8, 100);
        let importance =
            activation_importance(&bytes, &tasks, &["probe text"], ReasoningPreset::Off).unwrap();
        assert_eq!(importance.len(), 32);
        assert!((importance.iter().cloned().fold(0.0f32, f32::max) - 1.0).abs() < 1e-6);
        let prep = editable.prune(0.3, Some(&importance)).unwrap();
        eprintln!("{}", prep.status_line());
        assert!(prep.codes_zeroed > 0);
        assert!(prep.nonzero_fraction_after < prep.nonzero_fraction_before - 0.05);
        assert!(prep.code_sparsity_after > prep.code_sparsity_before);
        ReasoningCore::from_bytes(&editable.to_bytes()).unwrap();
        assert!(editable.prune(1.5, None).is_err());
    }

    #[test]
    fn task_vector_and_delta_roundtrip() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let base = EditableCore::parse(&base_bytes).unwrap();
        let mut edited = base.clone();
        edited.scale_role(TensorRole::Readout, 1.4, 1.0).unwrap();
        edited.scale_role(TensorRole::Liv, 0.85, 1.2).unwrap();
        edited.prune(0.1, None).unwrap();
        let edited_bytes = edited.to_bytes();
        // Delta export/import reproduces edited bytes exactly.
        let delta = export_delta(&base_bytes, &edited).unwrap();
        let applied = apply_delta(&base_bytes, &delta, true).unwrap();
        assert_eq!(applied.to_bytes(), edited_bytes);
        eprintln!(
            "delta bytes={} (base {} edited {})",
            delta.len(),
            base_bytes.len(),
            edited_bytes.len()
        );
        // Strict base mismatch and CRC corruption fail closed.
        let other_core = ReasoningCore::new(ReasoningConfig::tiny());
        assert!(apply_delta(&other_core.to_bytes(), &delta, true).is_err());
        let mut bad_delta = delta.clone();
        let n = bad_delta.len();
        bad_delta[n - 10] ^= 0xff;
        assert!(apply_delta(&base_bytes, &bad_delta, false).is_err());
        // Task-vector interpolate / subtract / extrapolate.
        let full_norm = edited.edit_norm_from(&base, true);
        let half = task_vector(&base, &edited, 0.5).unwrap();
        let half_norm = half.edit_norm_from(&base, true);
        eprintln!("task-vector edit norm full={full_norm:.4} half={half_norm:.4}");
        assert!(half_norm > 0.0 && half_norm < full_norm);
        assert_eq!(
            task_vector(&base, &edited, 0.0).unwrap().to_bytes(),
            base_bytes
        );
        assert_eq!(
            task_vector(&base, &edited, 1.0).unwrap().to_bytes(),
            edited_bytes
        );
        let subtracted = task_vector(&base, &edited, -1.0).unwrap();
        let readout_scale = subtracted.tensor("readout").unwrap().scale;
        let base_scale = base.tensor("readout").unwrap().scale;
        assert!(readout_scale < base_scale, "subtracting must move opposite");
        ReasoningCore::from_bytes(&half.to_bytes()).unwrap();
        // Shape mismatch fails.
        let tiny = EditableCore::parse(&other_core.to_bytes()).unwrap();
        assert!(task_vector(&base, &tiny, 0.5).is_err());
    }

    #[test]
    fn analytic_readout_scale_is_exact_for_aligned_tasks() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        let tasks = aligned_tasks(&core, 1.4, 12, 200);
        let s = analytic_readout_scale(&bytes, &tasks, ReasoningPreset::Off)
            .unwrap()
            .unwrap();
        eprintln!("analytic readout scale {s:.6} (target 1.4)");
        assert!((s - 1.4).abs() < 1e-4);
        // Role sensitivity: readout must be among the most sensitive.
        let sens = role_sensitivity(&bytes, &tasks, ReasoningPreset::Off, 0.05).unwrap();
        for s in &sens {
            eprintln!(
                "sensitivity {:<14} delta-loss {:+.6}",
                s.role.label(),
                s.delta_loss
            );
        }
        assert_eq!(sens.len(), 16);
        assert!(sens
            .iter()
            .any(|s| s.role == TensorRole::Readout && s.delta_loss < 0.0));
    }

    #[test]
    fn search_improves_heldout_and_gate_commits() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let search = aligned_tasks(&core, 1.4, 16, 300);
        let canary = aligned_tasks(&core, 1.4, 8, 400);
        let regression = aligned_tasks(&core, 1.4, 8, 500);
        let report = run_edit_session(
            &base_bytes,
            &search,
            &canary,
            &regression,
            &session_config(12, 7, 220),
        )
        .unwrap();
        eprintln!("{}", report.status_line());
        for line in report.panel_lines() {
            eprintln!("{line}");
        }
        assert!(report.committed, "gate must commit: {}", report.gate_reason);
        assert!(report.search_task_loss_after < report.search_task_loss_before * 0.2);
        assert!(report.canary_after.unwrap() < report.canary_before.unwrap() * 0.2);
        assert!(report.edit_norm > 0.0, "gain must come from a real edit");
        assert!(report.evaluations_used <= 220);
        assert_eq!(report.resident_bytes_before, report.resident_bytes_after);
        assert_eq!(report.serialized_len_before, report.serialized_len_after);
        assert_ne!(report.output_bytes, base_bytes);
        // Committed bytes load and reproduce the improvement.
        let check =
            evaluate_objective(&report.output_bytes, &canary, ReasoningPreset::Off).unwrap();
        assert!(check.task_loss < report.canary_before.unwrap() * 0.2);
        // Delta reproduces the committed output from base.
        let delta = report.delta_bytes.as_ref().expect("delta exported");
        let applied = apply_delta(&base_bytes, delta, true).unwrap();
        assert_eq!(applied.to_bytes(), report.output_bytes);
        eprintln!(
            "gain={:.6} edit-norm={:.4} gain-per-norm={:.6}",
            report.gain(),
            report.edit_norm,
            report.gain() / report.edit_norm
        );
    }

    #[test]
    fn rollback_is_byte_exact_when_gate_fails() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        // Search wants readout x1.4; canary wants x0.6: the candidate
        // must be rejected and the original bytes returned exactly.
        let search = aligned_tasks(&core, 1.4, 16, 600);
        let canary = aligned_tasks(&core, 0.6, 8, 700);
        let regression = aligned_tasks(&core, 1.4, 8, 800);
        let report = run_edit_session(
            &base_bytes,
            &search,
            &canary,
            &regression,
            &session_config(12, 7, 220),
        )
        .unwrap();
        eprintln!("{}", report.status_line());
        assert!(!report.committed);
        assert_eq!(
            report.output_bytes, base_bytes,
            "rollback must be byte-exact"
        );
        assert!(report.snapshot.matches(&report.output_bytes));
        assert!(report.gate_reason.contains("canary"));
        assert!(report.trace.iter().any(|e| e.operator == "gate_rollback"));
    }

    #[test]
    fn determinism_same_seed_same_result() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let search = aligned_tasks(&core, 1.3, 12, 900);
        let canary = aligned_tasks(&core, 1.3, 6, 1000);
        let cfg = session_config(8, 4, 140);
        let a = run_edit_session(&base_bytes, &search, &canary, &[], &cfg).unwrap();
        let b = run_edit_session(&base_bytes, &search, &canary, &[], &cfg).unwrap();
        eprintln!("run A: {}", a.status_line());
        eprintln!("run B: {}", b.status_line());
        assert_eq!(a.output_bytes, b.output_bytes);
        assert_eq!(
            a.search_objective_after.to_bits(),
            b.search_objective_after.to_bits()
        );
        assert_eq!(a.evaluations_used, b.evaluations_used);
    }

    #[test]
    fn trained_core_search_objective_never_worsens_and_ram_latency_measured() {
        // Briefly train a tiny core on the synthetic verified
        // curriculum, then let the editor search against held-out
        // curriculum tasks (anchor embed(query), target
        // embed(answer)) through reason().
        let mut core = ReasoningCore::new(small_config());
        let (train, held) = synthetic_curriculum(&core, 48, 24);
        let (before, after) = core.train_curriculum(&train, &held, 20, 0.05);
        eprintln!("curriculum held-out latent-map MSE {before:.6} -> {after:.6}");
        let base_bytes = core.to_bytes();
        let mk_tasks = |slice: &[(Vec<f32>, Vec<f32>)]| -> Vec<VerifiedTask> {
            slice
                .iter()
                .enumerate()
                .map(|(i, (anchor, target))| {
                    VerifiedTask::latent(&format!("held-{i}"), anchor.clone(), target.clone())
                })
                .collect()
        };
        let search = mk_tasks(&held[..16]);
        let canary = mk_tasks(&held[16..]);
        let t0 = Instant::now();
        let report = run_edit_session(
            &base_bytes,
            &search,
            &canary,
            &[],
            &session_config(8, 4, 140),
        )
        .unwrap();
        let wall_ms = t0.elapsed().as_millis();
        eprintln!("{}", report.status_line());
        eprintln!(
            "trained-core session wall={}ms evals={} avg-eval={:.2}ms resident={}B serialized={}B nonzero={:.3}",
            wall_ms,
            report.evaluations_used,
            wall_ms as f32 / report.evaluations_used.max(1) as f32,
            report.resident_bytes_before,
            report.serialized_len_before,
            report.nonzero_fraction_before
        );
        // Zero-param seed is always a candidate, so the best search
        // objective can never be worse than base (penalties aside,
        // task loss at the best total may trade a hair; assert the
        // total objective bound).
        assert!(report.search_objective_after <= report.search_objective_before + 1e-9);
        assert_eq!(report.resident_bytes_before, report.resident_bytes_after);
        if report.committed {
            assert!(report.canary_after.unwrap() < report.canary_before.unwrap());
        } else {
            assert_eq!(report.output_bytes, base_bytes);
        }
    }

    #[test]
    fn code_edit_search_path_and_budget_bounds() {
        // allow_code_edits exercises prune/ternary params in search;
        // a tiny evaluation budget must be respected.
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let search = aligned_tasks(&core, 1.25, 10, 1100);
        let canary = aligned_tasks(&core, 1.25, 6, 1200);
        let mut cfg = session_config(6, 3, 40);
        cfg.allow_code_edits = true;
        let report = run_edit_session(&base_bytes, &search, &canary, &[], &cfg).unwrap();
        eprintln!("{}", report.status_line());
        assert!(report.evaluations_used <= 40);
        assert!(report.search_objective_after <= report.search_objective_before + 1e-9);
        // Invalid inputs fail closed.
        assert!(run_edit_session(&base_bytes, &[], &[], &[], &cfg).is_err());
        assert!(run_edit_session(b"junk", &search, &[], &[], &cfg).is_err());
        let bad_task = VerifiedTask::latent("bad", vec![0.0; 4], vec![0.0; 4]);
        assert!(run_edit_session(&base_bytes, &[bad_task], &[], &[], &cfg).is_err());
    }
    #[test]
    fn branch_registry_completeness_and_operators() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        let mut editable = EditableCore::parse(&bytes).unwrap();
        let registry = branch_registry(&editable);
        assert_eq!(registry.len(), 9);
        // Every branch has editable tensors and/or codebook, plus
        // named scalars; scalar names across branches cover all 15.
        let mut scalar_names: Vec<&str> = Vec::new();
        for entry in &registry {
            eprintln!("{}", entry.status_line());
            assert!(
                entry.tensor_count > 0 || entry.codebook_entries > 0,
                "branch {} has no editable weights",
                entry.branch.label()
            );
            assert!(!entry.scalar_names.is_empty());
            assert!(entry.editable_values > 0);
            scalar_names.extend(entry.scalar_names.iter().copied());
        }
        scalar_names.sort();
        let mut all_names: Vec<&str> = ChimeraBlockScalars::NAMES.to_vec();
        all_names.sort();
        assert_eq!(scalar_names, all_names, "branch scalars must cover all 15");
        let rosa = registry
            .iter()
            .find(|e| e.branch == ChimeraBranch::Rosa)
            .unwrap();
        assert_eq!(rosa.codebook_entries, ROSA_CODEBOOK_LEN);
        for line in branch_registry_lines(&bytes).unwrap() {
            eprintln!("{line}");
        }
        // Operators: scale_branch / set_scalar / rosa edits all move
        // the serialized core and stay loadable.
        let anchor = core.embed("branch operator probe", &[0.0; 32]);
        let base_latent = core.reason(&anchor, ReasoningPreset::Off, None, &[]).latent;
        for branch in ChimeraBranch::all() {
            let mut e = EditableCore::parse(&bytes).unwrap();
            e.scale_branch(branch, 1.3, 1.0).unwrap();
            if branch == ChimeraBranch::Rosa {
                e.rosa_add(None, 0.1).unwrap();
            }
            for name in branch.scalar_names() {
                let current = e.scalars[0].get(name).unwrap();
                e.set_scalar(None, name, if current == 0.0 { 0.5 } else { 0.6 })
                    .unwrap();
            }
            let loaded = ReasoningCore::from_bytes(&e.to_bytes()).unwrap();
            let out = loaded.reason(&anchor, ReasoningPreset::Off, None, &[]);
            let delta: f32 = out
                .latent
                .iter()
                .zip(&base_latent)
                .map(|(a, b)| (a - b).abs())
                .sum();
            eprintln!("branch {} operator latent |delta|={delta:.6}", branch.label());
            if branch == ChimeraBranch::Jepa {
                // jepa_energy_gain is energy-only; jepa_gain/tensors
                // still move the latent.
                assert!(delta > 0.0);
            } else {
                assert!(delta > 1e-6, "branch {} edits must be live", branch.label());
            }
        }
        editable.set_rosa_entry(0, 123, 0.25).unwrap();
        assert_eq!(editable.rosa[0][123], 0.25);
        assert!(editable.set_scalar(None, "nope", 1.0).is_err());
        assert!(editable.set_scalar(Some(99), "liv_decay", 0.5).is_err());
        assert!(editable.set_rosa_entry(0, ROSA_CODEBOOK_LEN, 0.0).is_err());
        assert_eq!(ChimeraBranch::from_label("titans"), Some(ChimeraBranch::Titans));
    }

    #[test]
    fn keimrc2_editor_roundtrip_v1_load_delta_and_task_vector() {
        let core = ReasoningCore::new(small_config());
        let v2 = core.to_bytes();
        assert_eq!(&v2[..8], b"KEIMRC2\0");
        let mut editable = EditableCore::parse(&v2).unwrap();
        assert_eq!(editable.source_version, 2);
        assert_eq!(editable.to_bytes(), v2, "v2 round-trip byte-exact");
        // Edit ROSA + scalars, round-trip through editor and core.
        editable.rosa_add(None, 0.07).unwrap();
        editable.set_scalar(None, "liv_decay", 0.8).unwrap();
        editable.set_scalar(None, "titans_surprise", 0.9).unwrap();
        editable.set_scalar(None, "ttt_eta", 1.2).unwrap();
        let edited_bytes = editable.to_bytes();
        let reparsed = EditableCore::parse(&edited_bytes).unwrap();
        assert_eq!(reparsed.to_bytes(), edited_bytes);
        assert_eq!(reparsed.scalars[0].liv_decay, 0.8);
        let loaded = ReasoningCore::from_bytes(&edited_bytes).unwrap();
        assert_eq!(loaded.to_bytes(), edited_bytes);
        assert_eq!(loaded.block_scalars(0).unwrap().titans_surprise, 0.9);
        // Delta carries ROSA/scalar changes byte-exact.
        let delta = export_delta(&v2, &editable).unwrap();
        assert_eq!(&delta[..8], b"KEIMWD2\0");
        let applied = apply_delta(&v2, &delta, true).unwrap();
        assert_eq!(applied.to_bytes(), edited_bytes);
        // Task-vector interpolation moves ROSA/scalars halfway.
        let base = EditableCore::parse(&v2).unwrap();
        let half = task_vector(&base, &editable, 0.5).unwrap();
        assert!((half.scalars[0].liv_decay - 0.9).abs() < 1e-6);
        assert!((half.rosa[0][0] - (ROSA_DEFAULT_VALUE + 0.035)).abs() < 1e-6);
        // Legacy v1: loads at defaults, migrates to v2 on serialize,
        // and a session on a v1 base can still commit (size gate
        // compares against canonical v2) while rollback returns the
        // original v1 bytes.
        let v1 = core.to_bytes_v1();
        assert_eq!(&v1[..8], b"KEIMRC1\0");
        let legacy = EditableCore::parse(&v1).unwrap();
        assert_eq!(legacy.source_version, 1);
        assert!(legacy
            .rosa
            .iter()
            .flat_map(|c| c.iter())
            .all(|v| *v == ROSA_DEFAULT_VALUE));
        assert_eq!(legacy.scalars[0], ChimeraBlockScalars::default());
        assert_eq!(legacy.to_bytes(), v2, "v1 migrates to canonical v2");
        assert_eq!(legacy.to_bytes_v1(), v1, "v1 re-export byte-exact");
        let manifest = SnapshotManifest::of(&v1).unwrap();
        assert_eq!(manifest.format_version, 1);
        assert_eq!(manifest.rosa_entries, ROSA_CODEBOOK_LEN);
        eprintln!("{}", manifest.status_line());
        let search = aligned_tasks(&core, 1.4, 12, 300);
        let canary = aligned_tasks(&core, 1.4, 6, 400);
        let report = run_edit_session(&v1, &search, &canary, &[], &session_config(10, 6, 200))
            .unwrap();
        eprintln!("v1-base session: {}", report.status_line());
        assert!(report.committed, "v1 base must migrate+commit: {}", report.gate_reason);
        assert_eq!(&report.output_bytes[..8], b"KEIMRC2\0");
        let conflict_canary = aligned_tasks(&core, 0.6, 6, 700);
        let rolled = run_edit_session(
            &v1,
            &search,
            &conflict_canary,
            &[],
            &session_config(10, 6, 200),
        )
        .unwrap();
        assert!(!rolled.committed);
        assert_eq!(rolled.output_bytes, v1, "rollback returns original v1 bytes");
    }

    #[test]
    fn memory_tasks_branch_sessions_and_full_session() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        let set = memory_task_set(&core, 4, 0);
        assert_eq!(set.search.len(), 20);
        assert_eq!(set.held_out.len(), 20);
        for kind in MemoryTaskKind::all() {
            assert_eq!(
                set.search.iter().filter(|t| t.kind == kind).count(),
                4,
                "kind {} in search split",
                kind.label()
            );
            assert_eq!(
                set.held_out.iter().filter(|t| t.kind == kind).count(),
                4
            );
        }
        // Deterministic generation.
        let again = memory_task_set(&core, 4, 0);
        assert_eq!(again.search[0].anchor, set.search[0].anchor);
        assert_eq!(again.held_out[3].target, set.held_out[3].target);
        let base_search =
            evaluate_memory_objective(&bytes, &set.search, ReasoningPreset::Off).unwrap();
        let base_held =
            evaluate_memory_objective(&bytes, &set.held_out, ReasoningPreset::Off).unwrap();
        eprintln!("base {}", base_search.status_line());
        eprintln!("base held {}", base_held.status_line());
        assert_eq!(base_held.per_kind.len(), 5);
        // Per-branch sessions on memory tasks (canary = held-out).
        let config = EditSearchConfig {
            budget: EditBudget {
                max_evaluations: 260,
                max_time_ms: 120_000,
                max_delta_norm: 50.0,
                seed: 42,
                population: 12,
                generations: 7,
            },
            ..Default::default()
        };
        let results = run_branch_sessions(
            &bytes,
            &set.verified_search(),
            &set.verified_held_out(),
            &[],
            &config,
        )
        .unwrap();
        assert_eq!(results.len(), 9);
        for line in branch_session_table(&results) {
            eprintln!("{line}");
        }
        let committed = results.iter().filter(|r| r.committed).count();
        eprintln!("branches committed {committed}/9");
        assert!(committed >= 5, "most branches should gain: {committed}/9");
        for result in &results {
            if result.committed {
                assert!(result.gain > 0.0, "{} gain", result.branch.label());
                assert!(result.edit_norm > 0.0);
                assert!(
                    result.canary_after.unwrap() < result.canary_before.unwrap(),
                    "{} canary must improve",
                    result.branch.label()
                );
                assert_ne!(result.output_bytes, bytes);
                // Branch restriction: only this branch's params moved.
                for (name, value) in &result.report.best_params {
                    if value.abs() > 1e-9 {
                        let idx = PARAMS.iter().position(|p| p.name == name).unwrap();
                        assert_eq!(
                            param_branch(idx),
                            Some(result.branch),
                            "param {name} leaked into {} session",
                            result.branch.label()
                        );
                    }
                }
            } else {
                assert_eq!(
                    result.output_bytes, bytes,
                    "{} rollback must be byte-exact",
                    result.branch.label()
                );
            }
        }
        // Determinism: rerun one branch session, identical output.
        let mut one = config.clone();
        one.branch_mask = Some(vec![ChimeraBranch::Titans]);
        let a = run_edit_session(
            &bytes,
            &set.verified_search(),
            &set.verified_held_out(),
            &[],
            &one,
        )
        .unwrap();
        let b = run_edit_session(
            &bytes,
            &set.verified_search(),
            &set.verified_held_out(),
            &[],
            &one,
        )
        .unwrap();
        assert_eq!(a.output_bytes, b.output_bytes);
        assert_eq!(a.evaluations_used, b.evaluations_used);
        // Full session: memory + previous verified tasks combined.
        let previous_search = aligned_tasks(&core, 1.3, 8, 300);
        let previous_canary = aligned_tasks(&core, 1.3, 6, 400);
        let full_search = combined_objective_tasks(&set.search, &previous_search);
        let full_canary = combined_objective_tasks(&set.held_out, &previous_canary);
        let full =
            run_edit_session(&bytes, &full_search, &full_canary, &[], &config).unwrap();
        eprintln!("full {}", full.status_line());
        assert!(full.committed, "full session gate: {}", full.gate_reason);
        let held_after =
            evaluate_memory_objective(&full.output_bytes, &set.held_out, ReasoningPreset::Off)
                .unwrap();
        eprintln!("full held {}", held_after.status_line());
        assert!(
            held_after.loss < base_held.loss * 0.9,
            "held-out memory loss must improve from edits alone: {:.6} -> {:.6}",
            base_held.loss,
            held_after.loss
        );
    }

    #[test]
    fn conflicting_canary_rolls_back_per_branch() {
        let core = ReasoningCore::new(small_config());
        let bytes = core.to_bytes();
        // Search wants output x1.4, canary wants x0.6: branch edits
        // that chase the search objective hurt the canary and must
        // be rolled back byte-exact, per branch.
        let search = aligned_tasks(&core, 1.4, 10, 600);
        let canary = aligned_tasks(&core, 0.6, 6, 700);
        let config = EditSearchConfig {
            budget: EditBudget {
                max_evaluations: 260,
                max_time_ms: 120_000,
                max_delta_norm: 50.0,
                seed: 42,
                population: 12,
                generations: 7,
            },
            ..Default::default()
        };
        let results = run_branch_sessions(&bytes, &search, &canary, &[], &config).unwrap();
        for line in branch_session_table(&results) {
            eprintln!("conflict {line}");
        }
        let rolled = results.iter().filter(|r| !r.committed).count();
        eprintln!("conflict rolled-back {rolled}/9");
        assert!(rolled >= 7, "conflicting canary must roll back most branches");
        for result in &results {
            if result.committed {
                assert!(result.canary_after.unwrap() < result.canary_before.unwrap());
            } else {
                assert_eq!(result.output_bytes, bytes, "byte-exact rollback");
                assert!(result.gate_reason.contains("canary") || result.gate_reason.contains("identical"));
            }
        }
    }

    #[test]
    fn main_stack_adapters_titans_tier_weights_and_trace_fidelity() {
        use crate::chimera_state::{ChimeraState, Tier, TierWeights};
        use crate::titans::{TitansConfig, TitansMemory};
        // Cross-tier trace fidelity: exact at dim=32, near-exact up.
        let mut bus = ChimeraState::new(32);
        for i in 0..4 {
            bus.record_trace(
                &pattern_unit(32, 100 + i),
                &pattern_unit(32, 200 + i),
                Tier::One,
            );
        }
        let fid32 = cross_tier_trace_fidelity(&bus, 32);
        let fid64 = cross_tier_trace_fidelity(&bus, 64);
        eprintln!("trace fidelity mse dim32={fid32:.9} dim64={fid64:.9}");
        assert!(fid32 < 1e-9);
        assert!(fid64 < 1e-6);
        // TierWeights scaling: Titans/RMA/JEPA reachable, others error.
        let mut dense = TierWeights::Tier1Dense {
            dim: 4,
            hidden: 2,
            w1: vec![1.0; 8],
            w2: vec![2.0; 8],
        };
        let rec = scale_tier_weights(&mut dense, ChimeraBranch::Titans, 1.5).unwrap();
        eprintln!("{}", rec.status_line());
        if let TierWeights::Tier1Dense { w1, w2, .. } = &dense {
            assert!(w1.iter().all(|v| *v == 1.5));
            assert!(w2.iter().all(|v| *v == 3.0));
        } else {
            panic!("variant changed");
        }
        assert!(scale_tier_weights(&mut dense, ChimeraBranch::Liv, 1.5).is_err());
        let mut stored = TierWeights::Tier1StoredResidual {
            dim: 32,
            titans_config: None,
            titans_seed: 0,
            titans_residual: vec![1.0; 10],
            titans_outer: vec![1.0; 6],
            rma_config: None,
            rma_seed: 0,
            rma_params: vec![2.0; 5],
            jepa_online: Some(vec![3.0; 4]),
        };
        scale_tier_weights(&mut stored, ChimeraBranch::Rma, 0.5).unwrap();
        scale_tier_weights(&mut stored, ChimeraBranch::Jepa, 2.0).unwrap();
        if let TierWeights::Tier1StoredResidual {
            rma_params,
            jepa_online,
            ..
        } = &stored
        {
            assert!(rma_params.iter().all(|v| *v == 1.0));
            assert!(jepa_online.as_ref().unwrap().iter().all(|v| *v == 6.0));
        } else {
            panic!("variant changed");
        }
        let err = scale_tier_weights(&mut stored, ChimeraBranch::StateMatrix, 1.1)
            .unwrap_err();
        eprintln!("remainder error: {err}");
        assert!(err.contains("no flat main-stack accessor"));
        let mut external = TierWeights::Tier3External {
            external_id: "gguf".into(),
        };
        assert!(scale_tier_weights(&mut external, ChimeraBranch::Titans, 1.1).is_err());
        // TitansMemory programming with gate + exact rollback.
        let mut mem = TitansMemory::new(7, TitansConfig::new(32)).unwrap();
        let pairs = |offset: u64, n: usize| -> Vec<(Vec<f32>, Vec<f32>)> {
            (0..n)
                .map(|i| {
                    (
                        pattern_unit(32, offset + i as u64),
                        pattern_unit(32, offset + 1000 + i as u64)
                            .iter()
                            .map(|v| v * 0.5)
                            .collect(),
                    )
                })
                .collect()
        };
        let search_pairs = pairs(10, 8);
        let held_pairs = pairs(500, 8);
        let params_before = mem.params_flat();
        let report = edit_titans_memory(
            &mut mem,
            &search_pairs,
            &held_pairs,
            &TitansEditConfig::default(),
        )
        .unwrap();
        eprintln!("{}", report.status_line());
        assert!(report.search_loss_after < report.search_loss_before);
        if report.committed {
            assert!(report.held_out_loss_after < report.held_out_loss_before);
            assert_ne!(mem.params_flat(), params_before);
        } else {
            assert_eq!(
                mem.params_flat(),
                params_before,
                "titans rollback must leave memory exactly as found"
            );
        }
        assert!(edit_titans_memory(&mut mem, &[], &held_pairs, &TitansEditConfig::default()).is_err());
    }

    #[test]
    fn residual_delta_sq_exact_above_rank_16() {
        // Deterministic pseudo-random factors at ranks the old
        // factor-norm proxy mishandled (>16).
        let mk = |rows: usize, cols: usize, rank: usize, seed: u64| {
            let mut state = seed | 1;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state % 2000) as f32 / 1000.0) - 1.0
            };
            EditableTensor {
                name: "t".into(),
                role: TensorRole::Readout,
                layer: None,
                expert: None,
                rows,
                cols,
                scale: 0.1,
                codes: vec![0; rows * cols],
                res_u: (0..rows * rank).map(|_| next() * 0.3).collect(),
                res_v: (0..rank * cols).map(|_| next() * 0.3).collect(),
                rank,
            }
        };
        let brute_delta_sq = |a: &EditableTensor, b: &EditableTensor| -> f64 {
            (0..a.rows)
                .flat_map(|r| (0..a.cols).map(move |c| (r, c)))
                .map(|(r, c)| {
                    let d = a.residual_entry(r, c) as f64 - b.residual_entry(r, c) as f64;
                    d * d
                })
                .sum()
        };
        for rank in [17usize, 24, 40, 64] {
            let a = mk(12, 10, rank, 100 + rank as u64);
            let b = mk(12, 10, rank, 900 + rank as u64);
            let exact = brute_delta_sq(&a, &b);
            let got = residual_delta_sq(&a, &b) as f64;
            assert!(
                (got - exact).abs() <= exact.max(1.0) * 1e-4,
                "rank {rank}: delta_sq {got} vs brute {exact}"
            );
            // Identical tensors: zero (cross term cancels exactly).
            assert!(residual_delta_sq(&a, &a) <= 1e-5);
            // Sign flip U -> -U: factor norms are identical, so the
            // old proxy measured 0; the true delta is 2||UV||, i.e.
            // delta_sq = 4||UV||_F^2. Must not under-measure.
            let mut flipped = a.clone();
            flipped.res_u.iter_mut().for_each(|x| *x = -*x);
            assert_eq!(flipped.residual_norm(), a.residual_norm());
            let flip_exact = brute_delta_sq(&flipped, &a);
            let flip_got = residual_delta_sq(&flipped, &a) as f64;
            assert!(flip_exact > 0.0);
            assert!(
                (flip_got - flip_exact).abs() <= flip_exact.max(1.0) * 1e-4,
                "rank {rank} sign flip: delta_sq {flip_got} vs brute {flip_exact}"
            );
            // gram_frobenius_sq exact above rank 16 too (no upper-bound
            // fallback): compare against brute ||UV||_F^2.
            let brute_frob: f64 = (0..a.rows)
                .flat_map(|r| (0..a.cols).map(move |c| (r, c)))
                .map(|(r, c)| {
                    let e = a.residual_entry(r, c) as f64;
                    e * e
                })
                .sum();
            let got_frob = a.residual_frobenius_sq() as f64;
            assert!(
                (got_frob - brute_frob).abs() <= brute_frob.max(1.0) * 1e-4,
                "rank {rank}: frobenius_sq {got_frob} vs brute {brute_frob}"
            );
        }
    }

    #[test]
    fn titans_held_out_pairs_are_never_presented_before_scoring() {
        // Search and held-out pairs are unrelated patterns. With a
        // 3-evaluation budget the only candidate is scales (1,1),
        // reps=1: present search pairs once. Presenting the held-out
        // pairs before scoring (the old gate) would drop held-out
        // loss sharply and commit; scoring the programmed candidate
        // directly must not show that leak.
        let mut mem = TitansMemory::new(7, crate::titans::TitansConfig::new(32)).unwrap();
        let pairs = |offset: u64, n: usize| -> Vec<(Vec<f32>, Vec<f32>)> {
            (0..n)
                .map(|i| {
                    (
                        pattern_unit(32, offset + i as u64),
                        pattern_unit(32, offset + 1000 + i as u64)
                            .iter()
                            .map(|v| v * 0.5)
                            .collect(),
                    )
                })
                .collect()
        };
        let search_pairs = pairs(10, 8);
        let held_pairs = pairs(500, 8);
        let params_before = mem.params_flat();
        let config = TitansEditConfig {
            max_evaluations: 3,
            ..TitansEditConfig::default()
        };
        let report = edit_titans_memory(&mut mem, &search_pairs, &held_pairs, &config).unwrap();
        eprintln!("held-out gate: {}", report.status_line());
        assert!(report.search_loss_after < report.search_loss_before);
        // No leak: held-out loss stays near baseline (unrelated
        // search programming), it does not collapse the way
        // present-then-score recall would.
        assert!(
            report.held_out_loss_after > report.held_out_loss_before * 0.5,
            "held-out {:.6} -> {:.6} suggests held-out pairs were presented",
            report.held_out_loss_before,
            report.held_out_loss_after
        );
        if report.committed {
            // Committed memory's held-out loss is exactly the gated
            // number: nothing was presented after scoring either.
            let held_now = held_pairs
                .iter()
                .map(|(k, v)| mem.loss(k, v))
                .sum::<f32>()
                / held_pairs.len() as f32;
            assert_eq!(held_now, report.held_out_loss_after);
        } else {
            assert_eq!(mem.params_flat(), params_before, "rollback exact");
        }
    }

    #[test]
    fn nonfinite_config_rejected_and_population_clamped() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let search = aligned_tasks(&core, 1.4, 8, 2100);
        let canary = aligned_tasks(&core, 1.4, 4, 2200);
        for mutate in [
            (|c: &mut EditSearchConfig| c.min_canary_improvement = f32::NAN) as fn(&mut EditSearchConfig),
            |c: &mut EditSearchConfig| c.min_canary_improvement = f32::INFINITY,
            |c: &mut EditSearchConfig| c.regression_tolerance = f32::NAN,
            |c: &mut EditSearchConfig| c.regression_tolerance = f32::INFINITY,
            |c: &mut EditSearchConfig| c.budget.max_delta_norm = f32::NAN,
            |c: &mut EditSearchConfig| c.regression_tolerance = -1.0,
        ] {
            let mut cfg = session_config(4, 2, 40);
            mutate(&mut cfg);
            assert!(
                run_edit_session(&base_bytes, &search, &canary, &[], &cfg).is_err(),
                "non-finite/negative gate config must error, not commit"
            );
        }
        // Absurd population is clamped before allocation; a tiny
        // evaluation budget still bounds the session.
        let mut cfg = session_config(usize::MAX, 1, 6);
        cfg.use_analytic_seed = false;
        cfg.finite_diff_polish = false;
        let report = run_edit_session(&base_bytes, &search, &canary, &[], &cfg).unwrap();
        assert!(report.evaluations_used <= 6, "evals={}", report.evaluations_used);
    }

    #[test]
    fn empty_gate_sets_labeled_honestly_and_gate_evals_counted() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let search = aligned_tasks(&core, 1.4, 16, 2300);
        // No canary, no regression: commit may happen on search
        // improvement, but the reason must not claim canary success.
        let report =
            run_edit_session(&base_bytes, &search, &[], &[], &session_config(12, 7, 220))
                .unwrap();
        eprintln!("{}", report.status_line());
        if report.committed {
            assert!(
                report.gate_reason.contains("no canary set"),
                "gate_reason={}",
                report.gate_reason
            );
            assert!(!report.gate_reason.contains("canary improved,"));
            assert!(report.gate_reason.contains("no regression set"));
        }
        // Gate evaluations are counted: same search budget with a
        // canary+regression gate reports more evaluations than the
        // search-only run would allow, and stays within budget.
        let canary = aligned_tasks(&core, 1.4, 6, 2400);
        let regression = aligned_tasks(&core, 1.4, 6, 2500);
        let gated = run_edit_session(
            &base_bytes,
            &search,
            &canary,
            &regression,
            &session_config(6, 3, 40),
        )
        .unwrap();
        assert!(gated.evaluations_used <= 40, "evals={}", gated.evaluations_used);
        assert!(
            gated.evaluations_used >= 5,
            "gate evals must be counted: {}",
            gated.evaluations_used
        );
        if gated.committed {
            assert!(gated.gate_reason.contains("canary improved"));
            assert!(gated.delta_bytes.is_some());
        } else {
            assert!(gated.delta_bytes.is_none(), "rollback withholds delta");
        }
    }

    #[test]
    fn nonfinite_canary_loss_fails_gate_and_withholds_delta() {
        let core = ReasoningCore::new(small_config());
        let base_bytes = core.to_bytes();
        let search = aligned_tasks(&core, 1.4, 16, 2600);
        // Finite but huge targets overflow MSE to +inf.
        let dim = small_config().dim;
        let canary = vec![VerifiedTask::latent(
            "huge",
            vec![0.1; dim],
            vec![1e30; dim],
        )];
        let report = run_edit_session(
            &base_bytes,
            &search,
            &canary,
            &[],
            &session_config(12, 7, 220),
        )
        .unwrap();
        eprintln!("{}", report.status_line());
        assert!(!report.committed, "non-finite canary must not commit");
        assert_eq!(report.output_bytes, base_bytes);
        assert!(report.delta_bytes.is_none(), "rolled-back delta withheld");
        assert!(
            report.gate_reason.contains("non-finite"),
            "gate_reason={}",
            report.gate_reason
        );
    }

}
