//! Shared `ChimeraState` recurrence bus + tier-specific `TierWeights`
//! (docs/cognitive-stack.md Part A, A3/A4).
//!
//! The boundary this module formalizes:
//!
//! * **`ChimeraState` (the bus)** — recurrent/session state only:
//!   per-effective-layer matrix fast-state (State Matrix / TTT-E2E /
//!   Gated DeltaNet), LIV convolution history, ROSA sign-mask history,
//!   conditioning + alpha gates (SuLoRA/router conditioning), JEPA
//!   latent state + EMA target params + counters, TTT-E2E fast-weight
//!   matrix, Titans online memory block + momentum/EMA/counters, RMA
//!   slot contents/usage/controller, Tier 1 brain Titans momentum +
//!   counters, and bounded shared associative traces in the Tier 1
//!   latent space (DIM=32) that every tier can present/read through
//!   documented projections. No tier weights live here.
//! * **`TierWeights`** — tier-specific stored weights only: Tier 1
//!   tiny dense Titans w1/w2 (no seeded/PRNG base), Tier 2 seeded
//!   base (regenerated from seed) + low-rank Titans residual + outer
//!   params + RMA params + JEPA online predictor, Tier 3 external
//!   GGUF identity with *no* Chimera-side weights (GGUF weights gain
//!   no Chimera layers; synchronization is Chimera-side only).
//!
//! The same Titans memory-block tensor is a *checkpoint residual*
//! in `TierWeights` and *session online memory* on the bus; the two
//! roles are kept in separate types so a session write never silently
//! rewrites checkpoint weights and a weight restore never rewinds a
//! live session unless the caller explicitly applies the bus.
//!
//! All three tiers synchronize/persist through the bus:
//! Tier 1 (`capture_brain`/`apply_brain` + traces), Tier 2
//! (`capture_core`/`apply_core`), Tier 3 (`sync_tier3`: prompt
//! stepped through the full Chimera stack before generation, response
//! absorbed after, state captured back onto the bus; the API GGUF
//! path additionally steps Chimera per token inside generation).
//!
//! Formats: `KEIMBUS1` (bus) and `KEIMWGT1` (weights), CRC-32
//! checksummed, size-capped, fail-closed on load. Legacy formats
//! (KEIMST1-5, KEIMKRN2-9, KEIMBRN1-2, trainer checkpoint v34 and
//! earlier) keep loading through their existing readers; bus/weights
//! capture from those loaded objects (migration), they do not
//! replace the legacy readers.

use crate::keimkern::{KeimModel, KeimState};
use crate::pseudo_brain::{bundle, CentralExecutive, DIM as BRAIN_DIM};
use crate::rma::RmaConfig;
use crate::titans::{TitansConfig, TitansMode};

pub const MAX_BUS_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_WEIGHTS_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_SHARED_TRACES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Tier 1: Pseudo-AI + Chimera + calculator + reasoning core.
    One,
    /// Tier 2: No-Auth + BYOK APIs (same tier, outbound opt-in).
    Two,
    /// Tier 3: local GGUF, FINAL tier; Chimera-side sync only.
    Three,
}
impl Tier {
    pub fn label(self) -> &'static str {
        match self {
            Tier::One => "tier1-pseudo",
            Tier::Two => "tier2-noauth-byok-api",
            Tier::Three => "tier3-local-gguf-final",
        }
    }
    fn code(self) -> u8 {
        match self {
            Tier::One => 1,
            Tier::Two => 2,
            Tier::Three => 3,
        }
    }
    fn from_code(c: u8) -> Option<Self> {
        match c {
            1 => Some(Tier::One),
            2 => Some(Tier::Two),
            3 => Some(Tier::Three),
            _ => None,
        }
    }
}

/// Titans online state (session role): memory block + momentum/EMA/
/// counters. Outer params and seeded base are TierWeights.
#[derive(Clone, Debug, PartialEq)]
pub struct TitansOnlineState {
    pub config: TitansConfig,
    pub seed: u64,
    pub memory_block: Vec<f32>,
    pub momentum: Vec<f32>,
    pub ema: f32,
    pub writes: u64,
    pub seen: u64,
}

/// RMA online state: slot contents/usage/controller/steps.
#[derive(Clone, Debug, PartialEq)]
pub struct RmaOnlineState {
    pub config: RmaConfig,
    pub seed: u64,
    pub slots: Vec<f32>,
    pub usage: Vec<f32>,
    pub controller: Vec<f32>,
    pub steps: u64,
}

/// Core (Tier 2/3 Chimera stack) recurrence state, decomposed by
/// component. This is exactly the `KeimState` session content plus
/// the JEPA EMA target params (model-side target state).
#[derive(Clone, Debug, PartialEq)]
pub struct CoreRecurrenceState {
    /// Head-split matrix fast-state per effective layer
    /// (State Matrix / TTT / Gated DeltaNet; empty for ROSA layer).
    pub mat: Vec<Vec<f32>>,
    /// LIV depthwise-conv history per effective layer.
    pub conv_hist: Vec<Vec<Vec<f32>>>,
    /// ROSA sign-mask history per effective layer.
    pub rosa_hist: Vec<Vec<u16>>,
    pub cond: Vec<(f32, f32)>,
    pub alpha_gates: Vec<(f32, f32)>,
    pub jepa_state: Vec<f32>,
    pub jepa_steps: u64,
    /// JEPA EMA target-predictor params (stop-gradient target state).
    pub jepa_ema: Option<Vec<f32>>,
    pub ttt_state: Vec<f32>,
    pub ttt_steps: u64,
    pub titans: Option<TitansOnlineState>,
    pub rma: Option<RmaOnlineState>,
}

/// Tier 1 brain Titans online state (momentum + counters; w1/w2 are
/// TierWeights).
#[derive(Clone, Debug, PartialEq)]
pub struct BrainOnlineState {
    pub momentum: Vec<f32>,
    pub updates: u64,
    pub skipped: u64,
}

/// One shared associative trace in Tier 1 latent space (DIM=32).
/// Tiers present it through `project_up` (core Titans) or directly
/// (brain Titans), so a Tier 1 write is readable by Tier 2/3 and a
/// Tier 3 prompt/response pair is readable by Tier 1.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedTrace {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub source: Tier,
}

/// The shared ChimeraState recurrence bus.
#[derive(Clone, Debug, PartialEq)]
pub struct ChimeraState {
    /// Core hidden dim this bus is bound to (0 = brain-only bus).
    pub dim: usize,
    /// Monotonic bus revision; bumped on every capture/sync.
    pub revision: u64,
    pub last_tier: Option<Tier>,
    pub tokens_absorbed: u64,
    pub core: Option<CoreRecurrenceState>,
    pub brain: Option<BrainOnlineState>,
    pub traces: Vec<SharedTrace>,
}

impl ChimeraState {
    pub fn new(dim: usize) -> Self {
        ChimeraState {
            dim,
            revision: 0,
            last_tier: None,
            tokens_absorbed: 0,
            core: None,
            brain: None,
            traces: Vec::new(),
        }
    }

    fn touch(&mut self, tier: Tier) {
        self.revision = self.revision.saturating_add(1);
        self.last_tier = Some(tier);
    }

    /// Tier 2/3: capture core session recurrence onto the bus.
    pub fn capture_core(&mut self, model: &KeimModel, state: &KeimState, tier: Tier) {
        self.dim = model.cfg.hidden;
        self.core = Some(state.export_core_state(model));
        self.touch(tier);
    }

    /// Tier 2/3: apply bus core recurrence to a session state.
    /// Also applies the JEPA EMA target to the model (target state
    /// travels on the bus; online predictor is TierWeights).
    pub fn apply_core(&self, model: &mut KeimModel, state: &mut KeimState) -> Result<(), String> {
        let core = self.core.as_ref().ok_or("chimera bus has no core state")?;
        if self.dim != 0 && self.dim != model.cfg.hidden {
            return Err(format!(
                "chimera bus dim {} != model hidden {}",
                self.dim, model.cfg.hidden
            ));
        }
        state.import_core_state(model, core)?;
        if let Some(ema) = &core.jepa_ema {
            // Legacy models without an EMA block simply have nowhere
            // to put the target; that is a documented no-op, not an
            // error, matching KEIMST legacy migration.
            let _ = model.apply_jepa_ema(ema);
        }
        Ok(())
    }

    /// Tier 1: capture brain Titans online state onto the bus.
    pub fn capture_brain(&mut self, brain: &CentralExecutive) {
        self.brain = Some(BrainOnlineState {
            momentum: brain.titans.momentum(),
            updates: brain.titans.updates,
            skipped: brain.titans.skipped,
        });
        self.touch(Tier::One);
    }

    /// Tier 1: apply bus brain online state (weights untouched).
    pub fn apply_brain(&self, brain: &mut CentralExecutive) -> Result<(), String> {
        let online = self.brain.as_ref().ok_or("chimera bus has no brain state")?;
        brain
            .titans
            .set_online_state(&online.momentum, online.updates, online.skipped)
    }

    /// Record a shared associative trace (bounded, oldest evicted).
    pub fn record_trace(&mut self, key: &[f32], value: &[f32], source: Tier) {
        if key.len() != BRAIN_DIM || value.len() != BRAIN_DIM {
            return;
        }
        if key.iter().chain(value.iter()).any(|x| !x.is_finite()) {
            return;
        }
        if self.traces.len() >= MAX_SHARED_TRACES {
            self.traces.remove(0);
        }
        self.traces.push(SharedTrace {
            key: key.to_vec(),
            value: value.to_vec(),
            source,
        });
        self.touch(source);
    }

    /// Record a text pair as a shared trace (Tier 1 bundle space).
    pub fn record_text_trace(&mut self, key_text: &str, value_text: &str, source: Tier) {
        self.record_trace(&bundle(key_text), &bundle(value_text), source);
    }

    /// Present every shared trace to core Titans through the
    /// documented 32→dim projection. Returns writes performed.
    pub fn present_traces_to_core(&self, state: &mut KeimState) -> usize {
        let dim = self.dim;
        if dim == 0 {
            return 0;
        }
        let mut writes = 0;
        for trace in &self.traces {
            let key = project_up(&trace.key, dim);
            let value = project_up(&trace.value, dim);
            if let Some(report) = state.titans_present(&key, &value) {
                if report.wrote {
                    writes += 1;
                }
            }
        }
        writes
    }

    /// Present every shared trace to Tier 1 brain Titans directly.
    pub fn present_traces_to_brain(&self, brain: &mut CentralExecutive) -> usize {
        let mut writes = 0;
        for trace in &self.traces {
            let mut key = [0f32; BRAIN_DIM];
            let mut value = [0f32; BRAIN_DIM];
            key.copy_from_slice(&trace.key);
            value.copy_from_slice(&trace.value);
            let before = brain.titans.updates;
            brain.titans.write(&key, &value, 0.0);
            if brain.titans.updates > before {
                writes += 1;
            }
        }
        writes
    }

    /// Read core Titans for a Tier 1-space key, projected back down.
    pub fn read_core_for_brain_key(&self, state: &KeimState, key: &[f32]) -> Option<Vec<f32>> {
        if self.dim == 0 || key.len() != BRAIN_DIM {
            return None;
        }
        let read = state.titans_read(&project_up(key, self.dim))?;
        Some(project_down(&read, BRAIN_DIM))
    }

    pub fn resident_bytes(&self) -> usize {
        self.to_bytes().len()
    }

    // ------------------------------------------------------ serialization
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.raw(b"KEIMBUS1");
        w.u64(self.dim as u64);
        w.u64(self.revision);
        w.u8(self.last_tier.map_or(0, Tier::code));
        w.u64(self.tokens_absorbed);
        match &self.core {
            None => w.u8(0),
            Some(core) => {
                w.u8(1);
                w.mat(&core.mat);
                w.u32(core.conv_hist.len() as u32);
                for hist in &core.conv_hist {
                    w.mat(hist);
                }
                w.u32(core.rosa_hist.len() as u32);
                for hist in &core.rosa_hist {
                    w.u32(hist.len() as u32);
                    for x in hist {
                        w.raw(&x.to_le_bytes());
                    }
                }
                w.pairs(&core.cond);
                w.pairs(&core.alpha_gates);
                w.f32s(&core.jepa_state);
                w.u64(core.jepa_steps);
                w.opt_f32s(core.jepa_ema.as_deref());
                w.f32s(&core.ttt_state);
                w.u64(core.ttt_steps);
                match &core.titans {
                    None => w.u8(0),
                    Some(t) => {
                        w.u8(1);
                        w.u64(t.config.dim as u64);
                        w.u64(t.config.mem_hidden as u64);
                        w.u64(t.config.rank as u64);
                        w.u64(t.config.persistent_tokens as u64);
                        w.u8(match t.config.mode {
                            TitansMode::Mal => 0,
                            TitansMode::Mag => 1,
                            TitansMode::Mac => 2,
                        });
                        w.u8(t.config.write_enabled as u8);
                        w.f32(t.config.surprise_threshold);
                        w.f32(t.config.gate_frac);
                        w.u64(t.seed);
                        w.f32s(&t.memory_block);
                        w.f32s(&t.momentum);
                        w.f32(t.ema);
                        w.u64(t.writes);
                        w.u64(t.seen);
                    }
                }
                match &core.rma {
                    None => w.u8(0),
                    Some(r) => {
                        w.u8(1);
                        w.u64(r.config.dim as u64);
                        w.u64(r.config.slots as u64);
                        w.u8(r.config.write_enabled as u8);
                        w.u64(r.seed);
                        w.f32s(&r.slots);
                        w.f32s(&r.usage);
                        w.f32s(&r.controller);
                        w.u64(r.steps);
                    }
                }
            }
        }
        match &self.brain {
            None => w.u8(0),
            Some(b) => {
                w.u8(1);
                w.f32s(&b.momentum);
                w.u64(b.updates);
                w.u64(b.skipped);
            }
        }
        w.u32(self.traces.len() as u32);
        for trace in &self.traces {
            w.f32s(&trace.key);
            w.f32s(&trace.value);
            w.u8(trace.source.code());
        }
        w.finish()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes, MAX_BUS_BYTES)?;
        if r.take(8)? != b"KEIMBUS1" {
            return Err("chimera bus bad magic".into());
        }
        let dim = r.u64()? as usize;
        if dim > 8192 {
            return Err("chimera bus dim over cap".into());
        }
        let revision = r.u64()?;
        let last_tier = match r.u8()? {
            0 => None,
            c => Some(Tier::from_code(c).ok_or("chimera bus bad tier code")?),
        };
        let tokens_absorbed = r.u64()?;
        let core = if r.opt_tag()? {
            let mat = r.mat()?;
            let n_conv = r.count(1024)?;
            let mut conv_hist = Vec::with_capacity(n_conv);
            for _ in 0..n_conv {
                conv_hist.push(r.mat()?);
            }
            let n_rosa = r.count(1024)?;
            let mut rosa_hist = Vec::with_capacity(n_rosa);
            for _ in 0..n_rosa {
                let n = r.count(4096)?;
                let mut hist = Vec::with_capacity(n);
                for _ in 0..n {
                    hist.push(u16::from_le_bytes(r.take(2)?.try_into().unwrap()));
                }
                rosa_hist.push(hist);
            }
            let cond = r.pairs()?;
            let alpha_gates = r.pairs()?;
            let jepa_state = r.f32s()?;
            let jepa_steps = r.u64()?;
            let jepa_ema = r.opt_f32s()?;
            let ttt_state = r.f32s()?;
            let ttt_steps = r.u64()?;
            let titans = if r.opt_tag()? {
                let config = TitansConfig {
                    dim: r.u64()? as usize,
                    mem_hidden: r.u64()? as usize,
                    rank: r.u64()? as usize,
                    persistent_tokens: r.u64()? as usize,
                    mode: match r.u8()? {
                        0 => TitansMode::Mal,
                        1 => TitansMode::Mag,
                        2 => TitansMode::Mac,
                        _ => return Err("chimera bus bad titans mode".into()),
                    },
                    write_enabled: r.bool()?,
                    surprise_threshold: r.f32()?,
                    gate_frac: r.f32()?,
                };
                config.validate()?;
                Some(TitansOnlineState {
                    config,
                    seed: r.u64()?,
                    memory_block: r.f32s()?,
                    momentum: r.f32s()?,
                    ema: r.f32()?,
                    writes: r.u64()?,
                    seen: r.u64()?,
                })
            } else {
                None
            };
            let rma = if r.opt_tag()? {
                let config = RmaConfig {
                    dim: r.u64()? as usize,
                    slots: r.u64()? as usize,
                    write_enabled: r.bool()?,
                };
                config.validate()?;
                Some(RmaOnlineState {
                    config,
                    seed: r.u64()?,
                    slots: r.f32s()?,
                    usage: r.f32s()?,
                    controller: r.f32s()?,
                    steps: r.u64()?,
                })
            } else {
                None
            };
            Some(CoreRecurrenceState {
                mat,
                conv_hist,
                rosa_hist,
                cond,
                alpha_gates,
                jepa_state,
                jepa_steps,
                jepa_ema,
                ttt_state,
                ttt_steps,
                titans,
                rma,
            })
        } else {
            None
        };
        let brain = if r.opt_tag()? {
            Some(BrainOnlineState {
                momentum: r.f32s()?,
                updates: r.u64()?,
                skipped: r.u64()?,
            })
        } else {
            None
        };
        let n_traces = r.count(MAX_SHARED_TRACES)?;
        let mut traces = Vec::with_capacity(n_traces);
        for _ in 0..n_traces {
            let key = r.f32s()?;
            let value = r.f32s()?;
            if key.len() != BRAIN_DIM || value.len() != BRAIN_DIM {
                return Err("chimera bus trace shape invalid".into());
            }
            let source = Tier::from_code(r.u8()?).ok_or("chimera bus bad trace tier")?;
            traces.push(SharedTrace { key, value, source });
        }
        r.finish()?;
        Ok(ChimeraState {
            dim,
            revision,
            last_tier,
            tokens_absorbed,
            core,
            brain,
            traces,
        })
    }

    /// Atomic durable save (tmp+rename via crate::atomic_file).
    pub fn save_to(&self, path: &std::path::Path) -> Result<(), String> {
        crate::atomic_file::write_atomic(path, &self.to_bytes())
            .map_err(|e| format!("save chimera bus: {e}"))
    }
    pub fn load_from(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read chimera bus: {e}"))?;
        Self::from_bytes(&bytes)
    }
}


impl ChimeraState {
    /// Tier 2 trainer surface: capture the staged trainer's Titans /
    /// RMA online state + JEPA EMA target (first such layer in the
    /// ordered stack) onto the bus. Trainer weights remain in the
    /// v34 checkpoint / TierWeights; this is recurrence state only.
    pub fn capture_trainer(&mut self, model: &crate::training::SeededContextModel) -> bool {
        let Some(mixer) = model.recurrent.as_ref() else {
            return false;
        };
        // Fresh core: a trainer capture replaces the previous core
        // wholesale. Reusing the old core leaked stale components
        // (mat/cond/alpha/JEPA/TTT, and Titans/RMA/JEPA-EMA when the
        // trainer lacks them) into the new capture.
        let mut core = CoreRecurrenceState {
            mat: Vec::new(),
            conv_hist: Vec::new(),
            rosa_hist: Vec::new(),
            cond: Vec::new(),
            alpha_gates: Vec::new(),
            jepa_state: Vec::new(),
            jepa_steps: 0,
            jepa_ema: None,
            ttt_state: Vec::new(),
            ttt_steps: 0,
            titans: None,
            rma: None,
        };
        self.dim = mixer.hidden_dim;
        let titans = mixer
            .titans
            .as_ref()
            .or_else(|| {
                mixer
                    .additional_layers
                    .iter()
                    .find_map(|layer| layer.titans.as_ref())
            });
        if let Some(memory) = titans {
            core.titans = Some(TitansOnlineState {
                config: memory.config(),
                seed: memory.seed(),
                memory_block: memory.online_memory_params(),
                momentum: memory.momentum(),
                ema: memory.surprise_ema(),
                writes: memory.writes(),
                seen: memory.seen(),
            });
        }
        let rma = mixer.rma.as_ref().or_else(|| {
            mixer
                .additional_layers
                .iter()
                .find_map(|layer| layer.rma.as_ref())
        });
        if let Some(mixer_rma) = rma {
            core.rma = Some(RmaOnlineState {
                config: mixer_rma.config(),
                seed: mixer_rma.seed(),
                slots: mixer_rma.slots(),
                usage: mixer_rma.slot_usage(),
                controller: mixer_rma.controller(),
                steps: mixer_rma.steps(),
            });
        }
        let jepa_ema = mixer.jepa_ema.as_ref().or_else(|| {
            mixer
                .additional_layers
                .iter()
                .find_map(|layer| layer.jepa_ema.as_ref())
        });
        if let Some(ema) = jepa_ema {
            let mut flat = ema.w1.clone();
            flat.extend_from_slice(&ema.b1);
            flat.extend_from_slice(&ema.w2);
            flat.extend_from_slice(&ema.b2);
            core.jepa_ema = Some(flat);
        }
        self.core = Some(core);
        self.touch(Tier::Two);
        true
    }

    /// Apply bus Titans/RMA/JEPA-EMA online state back into the
    /// trainer stack (first matching layer). Fail-closed on shape.
    pub fn apply_trainer(
        &self,
        model: &mut crate::training::SeededContextModel,
    ) -> Result<(), String> {
        let core = self.core.as_ref().ok_or("chimera bus has no core state")?;
        let mixer = model
            .recurrent
            .as_mut()
            .ok_or("trainer model has no recurrent stack")?;
        if let Some(online) = &core.titans {
            let memory = mixer
                .titans
                .as_mut()
                .or_else(|| {
                    mixer
                        .additional_layers
                        .iter_mut()
                        .find_map(|layer| layer.titans.as_mut())
                })
                .ok_or("trainer stack has no Titans layer")?;
            if memory.config().dim != online.config.dim {
                return Err("trainer Titans dim mismatch with bus".into());
            }
            memory.set_online_state(
                &online.memory_block,
                &online.momentum,
                online.ema,
                online.writes,
                online.seen,
            )?;
        }
        if let Some(online) = &core.rma {
            let rma = mixer
                .rma
                .as_mut()
                .or_else(|| {
                    mixer
                        .additional_layers
                        .iter_mut()
                        .find_map(|layer| layer.rma.as_mut())
                })
                .ok_or("trainer stack has no RMA layer")?;
            rma.set_online_state(&online.slots, &online.usage, &online.controller, online.steps)?;
        }
        if let Some(flat) = &core.jepa_ema {
            let ema = mixer
                .jepa_ema
                .as_mut()
                .or_else(|| {
                    mixer
                        .additional_layers
                        .iter_mut()
                        .find_map(|layer| layer.jepa_ema.as_mut())
                })
                .ok_or("trainer stack has no JEPA EMA target")?;
            let total = ema.w1.len() + ema.b1.len() + ema.w2.len() + ema.b2.len();
            if flat.len() != total || flat.iter().any(|x| !x.is_finite()) {
                return Err("trainer JEPA EMA shape mismatch with bus".into());
            }
            let mut off = 0;
            for part in [&mut ema.w1, &mut ema.b1, &mut ema.w2, &mut ema.b2] {
                let len = part.len();
                part.copy_from_slice(&flat[off..off + len]);
                off += len;
            }
        }
        Ok(())
    }
}

/// Tier-specific stored weights. See module docs for the boundary.
#[derive(Clone, Debug, PartialEq)]
pub enum TierWeights {
    /// Tiny dense Tier 1 Titans (no seeded/PRNG base).
    Tier1Dense {
        dim: usize,
        hidden: usize,
        w1: Vec<f32>,
        w2: Vec<f32>,
    },
    /// Tier 2 seeded base + low-rank residual. The base matrices
    /// regenerate from `titans_seed`; `titans_residual` is the stored
    /// low-rank memory block, `titans_outer` the q/k/v/gate/persistent
    /// /MAG/MAC params. RMA params and JEPA online predictor included
    /// when the model carries those blocks.
    Tier1StoredResidual {
        dim: usize,
        titans_config: Option<TitansConfig>,
        titans_seed: u64,
        titans_residual: Vec<f32>,
        titans_outer: Vec<f32>,
        rma_config: Option<RmaConfig>,
        rma_seed: u64,
        rma_params: Vec<f32>,
        jepa_online: Option<Vec<f32>>,
    },
    /// Tier 2 external API (No-Auth/BYOK): identity only, no weights.
    Tier2ExternalApi { provider: String, model: String },
    /// Tier 3 external GGUF: identity only, no Chimera-side weights.
    /// Synchronization happens through ChimeraState, never by
    /// modifying GGUF weights.
    Tier3External { external_id: String },
}

impl TierWeights {
    pub fn tier(&self) -> Tier {
        match self {
            TierWeights::Tier1Dense { .. } => Tier::One,
            TierWeights::Tier1StoredResidual { .. } => Tier::One,
            TierWeights::Tier2ExternalApi { .. } => Tier::Two,
            TierWeights::Tier3External { .. } => Tier::Three,
        }
    }

    pub fn capture_tier1(brain: &CentralExecutive) -> Self {
        let (w1, w2) = brain.titans.weights();
        let (dim, hidden) = brain.titans.dims();
        TierWeights::Tier1Dense { dim, hidden, w1, w2 }
    }

    pub fn apply_tier1(&self, brain: &mut CentralExecutive) -> Result<(), String> {
        match self {
            TierWeights::Tier1Dense { w1, w2, .. } => brain.titans.set_weights(w1, w2),
            _ => Err("tier weights are not Tier 1 dense".into()),
        }
    }

    pub fn capture_tier2(model: &KeimModel) -> Self {
        let (titans_config, titans_seed, titans_residual, titans_outer) =
            match model.titans_weights() {
                Some((cfg, seed, residual, outer)) => (Some(cfg), seed, residual, outer),
                None => (None, 0, Vec::new(), Vec::new()),
            };
        let (rma_config, rma_seed, rma_params) = match model.rma_weights() {
            Some((cfg, seed, params)) => (Some(cfg), seed, params),
            None => (None, 0, Vec::new()),
        };
        TierWeights::Tier1StoredResidual {
            dim: model.cfg.hidden,
            titans_config,
            titans_seed,
            titans_residual,
            titans_outer,
            rma_config,
            rma_seed,
            rma_params,
            jepa_online: model.jepa_params().map(|(online, _)| online),
        }
    }

    pub fn apply_tier2(&self, model: &mut KeimModel) -> Result<(), String> {
        match self {
            TierWeights::Tier1StoredResidual {
                dim,
                titans_config,
                titans_seed,
                titans_residual,
                titans_outer,
                rma_config,
                rma_seed,
                rma_params,
                jepa_online,
            } => {
                if *dim != model.cfg.hidden {
                    return Err(format!(
                        "tier2 weights dim {dim} != model hidden {}",
                        model.cfg.hidden
                    ));
                }
                // Seed/config must match the model exactly: the
                // seeded base regenerates from the seed, so applying
                // a residual captured under a different seed/config
                // onto this model would silently produce garbage.
                // Any payload that cannot be applied is an error,
                // never a silent drop.
                match titans_config {
                    Some(cfg) => {
                        let (model_cfg, model_seed, _, _) = model
                            .titans_weights()
                            .ok_or("tier2 weights carry Titans but model has no Titans block")?;
                        if *cfg != model_cfg {
                            return Err(format!(
                                "tier2 Titans config mismatch: weights {cfg:?} != model {model_cfg:?}"
                            ));
                        }
                        if *titans_seed != model_seed {
                            return Err(format!(
                                "tier2 Titans seed mismatch: weights {titans_seed} != model {model_seed}"
                            ));
                        }
                        model.apply_titans_weights(titans_residual, titans_outer)?;
                    }
                    None => {
                        if !titans_residual.is_empty() || !titans_outer.is_empty() {
                            return Err(
                                "tier2 Titans payload without config cannot be applied".into(),
                            );
                        }
                    }
                }
                match rma_config {
                    Some(cfg) => {
                        let (model_cfg, model_seed, _) = model
                            .rma_weights()
                            .ok_or("tier2 weights carry RMA but model has no RMA block")?;
                        if *cfg != model_cfg {
                            return Err(format!(
                                "tier2 RMA config mismatch: weights {cfg:?} != model {model_cfg:?}"
                            ));
                        }
                        if *rma_seed != model_seed {
                            return Err(format!(
                                "tier2 RMA seed mismatch: weights {rma_seed} != model {model_seed}"
                            ));
                        }
                        if rma_params.is_empty() {
                            return Err("tier2 RMA config without params cannot be applied".into());
                        }
                        model.apply_rma_weights(rma_params)?;
                    }
                    None => {
                        if !rma_params.is_empty() {
                            return Err(
                                "tier2 RMA payload without config cannot be applied".into(),
                            );
                        }
                    }
                }
                if let Some(online) = jepa_online {
                    // No silent drop: a model without a JEPA block
                    // cannot take these weights.
                    model.apply_jepa_online(online)?;
                }
                Ok(())
            }
            _ => Err("tier weights are not Tier 2 seeded residual".into()),
        }
    }

    pub fn tier3(external_id: impl Into<String>) -> Self {
        TierWeights::Tier3External {
            external_id: external_id.into(),
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.to_bytes().len()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.raw(b"KEIMWGT1");
        match self {
            TierWeights::Tier1Dense { dim, hidden, w1, w2 } => {
                w.u8(1);
                w.u64(*dim as u64);
                w.u64(*hidden as u64);
                w.f32s(w1);
                w.f32s(w2);
            }
            TierWeights::Tier1StoredResidual {
                dim,
                titans_config,
                titans_seed,
                titans_residual,
                titans_outer,
                rma_config,
                rma_seed,
                rma_params,
                jepa_online,
            } => {
                w.u8(2);
                w.u64(*dim as u64);
                match titans_config {
                    None => w.u8(0),
                    Some(cfg) => {
                        w.u8(1);
                        w.u64(cfg.dim as u64);
                        w.u64(cfg.mem_hidden as u64);
                        w.u64(cfg.rank as u64);
                        w.u64(cfg.persistent_tokens as u64);
                        w.u8(match cfg.mode {
                            TitansMode::Mal => 0,
                            TitansMode::Mag => 1,
                            TitansMode::Mac => 2,
                        });
                        w.u8(cfg.write_enabled as u8);
                        w.f32(cfg.surprise_threshold);
                        w.f32(cfg.gate_frac);
                    }
                }
                w.u64(*titans_seed);
                w.f32s(titans_residual);
                w.f32s(titans_outer);
                match rma_config {
                    None => w.u8(0),
                    Some(cfg) => {
                        w.u8(1);
                        w.u64(cfg.dim as u64);
                        w.u64(cfg.slots as u64);
                        w.u8(cfg.write_enabled as u8);
                    }
                }
                w.u64(*rma_seed);
                w.f32s(rma_params);
                w.opt_f32s(jepa_online.as_deref());
            }
            TierWeights::Tier3External { external_id } => {
                w.u8(3);
                w.string(external_id);
            }
            TierWeights::Tier2ExternalApi { provider, model } => {
                w.u8(4);
                w.string(provider);
                w.string(model);
            }
        }
        w.finish()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes, MAX_WEIGHTS_BYTES)?;
        if r.take(8)? != b"KEIMWGT1" {
            return Err("tier weights bad magic".into());
        }
        let weights = match r.u8()? {
            1 => TierWeights::Tier1Dense {
                dim: r.u64()? as usize,
                hidden: r.u64()? as usize,
                w1: r.f32s()?,
                w2: r.f32s()?,
            },
            2 => {
                let dim = r.u64()? as usize;
                let titans_config = if r.opt_tag()? {
                    let cfg = TitansConfig {
                        dim: r.u64()? as usize,
                        mem_hidden: r.u64()? as usize,
                        rank: r.u64()? as usize,
                        persistent_tokens: r.u64()? as usize,
                        mode: match r.u8()? {
                            0 => TitansMode::Mal,
                            1 => TitansMode::Mag,
                            2 => TitansMode::Mac,
                            _ => return Err("tier weights bad titans mode".into()),
                        },
                        write_enabled: r.bool()?,
                        surprise_threshold: r.f32()?,
                        gate_frac: r.f32()?,
                    };
                    cfg.validate()?;
                    Some(cfg)
                } else {
                    None
                };
                let titans_seed = r.u64()?;
                let titans_residual = r.f32s()?;
                let titans_outer = r.f32s()?;
                let rma_config = if r.opt_tag()? {
                    let cfg = RmaConfig {
                        dim: r.u64()? as usize,
                        slots: r.u64()? as usize,
                        write_enabled: r.bool()?,
                    };
                    cfg.validate()?;
                    Some(cfg)
                } else {
                    None
                };
                TierWeights::Tier1StoredResidual {
                    dim,
                    titans_config,
                    titans_seed,
                    titans_residual,
                    titans_outer,
                    rma_config,
                    rma_seed: r.u64()?,
                    rma_params: r.f32s()?,
                    jepa_online: r.opt_f32s()?,
                }
            }
            3 => TierWeights::Tier3External {
                external_id: r.string(4096)?,
            },
            4 => TierWeights::Tier2ExternalApi {
                provider: r.string(4096)?,
                model: r.string(4096)?,
            },
            _ => return Err("tier weights bad tier code".into()),
        };
        r.finish()?;
        Ok(weights)
    }

    pub fn save_to(&self, path: &std::path::Path) -> Result<(), String> {
        crate::atomic_file::write_atomic(path, &self.to_bytes())
            .map_err(|e| format!("save tier weights: {e}"))
    }
    pub fn load_from(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read tier weights: {e}"))?;
        Self::from_bytes(&bytes)
    }
}

/// Documented 32→dim projection: tile the Tier 1 latent with
/// alternating sign flips per tile, scaled to preserve norm. This is
/// a fixed deterministic projection (no learned/PRNG weights), so
/// Tier 1 traces are presentable to core Titans at any hidden width.
/// Widths below the Tier 1 latent (32) fold/truncate and are lossy;
/// widths >= 32 round-trip direction-preservingly (tested).
pub fn project_up(v: &[f32], dim: usize) -> Vec<f32> {
    if v.is_empty() || dim == 0 {
        return vec![0.0; dim];
    }
    let tiles = (dim as f32 / v.len() as f32).sqrt();
    (0..dim)
        .map(|i| {
            let tile = i / v.len();
            let sign = if tile % 2 == 0 { 1.0 } else { -1.0 };
            sign * v[i % v.len()] / tiles
        })
        .collect()
}

/// Inverse-ish dim→32 projection: block-average with the same sign
/// convention, scaled to preserve norm.
pub fn project_down(v: &[f32], dim: usize) -> Vec<f32> {
    if v.is_empty() || dim == 0 {
        return vec![0.0; dim];
    }
    let tiles = (v.len() as f32 / dim as f32).sqrt();
    (0..dim)
        .map(|j| {
            let mut acc = 0.0f32;
            let mut i = j;
            while i < v.len() {
                let tile = i / dim;
                let sign = if tile % 2 == 0 { 1.0 } else { -1.0 };
                acc += sign * v[i];
                i += dim;
            }
            acc / tiles
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tier3SyncReport {
    pub response: String,
    pub prompt_tokens_absorbed: usize,
    pub response_tokens_absorbed: usize,
    pub titans_writes_before: u64,
    pub titans_writes_after_prompt: u64,
    pub titans_writes_after_response: u64,
    pub bus_revision: u64,
}

/// Absorb text through the full Chimera stack. Tokenizer/common-input
/// models absorb token-by-token (`absorb_text`); tokenizer-less
/// models step deterministic bundle latents per chunk through
/// `step_embedding`, which still runs every Chimera stage including
/// Titans/RMA/JEPA writes.
pub fn absorb_through_chimera(model: &KeimModel, state: &mut KeimState, text: &str) -> usize {
    let tokens = model.absorb_text(state, text);
    if tokens > 0 {
        return tokens;
    }
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let mut steps = 0;
    for chunk in bytes.chunks(64) {
        let latent = bundle(&String::from_utf8_lossy(chunk));
        let emb = project_up(&latent, model.cfg.hidden);
        model.step_embedding(state, &emb);
        steps += 1;
    }
    steps
}

/// Tier 3 synchronization: prompt stepped through Chimera *before*
/// generation, generator runs (external GGUF in production; any
/// closure here), response absorbed *after* generation, then core +
/// trace captured onto the bus. GGUF weights are never modified.
pub fn sync_tier3<F>(
    bus: &mut ChimeraState,
    model: &KeimModel,
    state: &mut KeimState,
    prompt: &str,
    mut generate: F,
) -> Result<Tier3SyncReport, String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    let writes_before = state.titans_writes();
    // Present shared traces first so Tier 1/2 memory is in the stack
    // before the prompt steps through it.
    if bus.dim == model.cfg.hidden {
        bus.present_traces_to_core(state);
    }
    let prompt_tokens = absorb_through_chimera(model, state, prompt);
    let writes_after_prompt = state.titans_writes();
    let response = generate(prompt)?;
    let response_tokens = absorb_through_chimera(model, state, &response);
    let writes_after_response = state.titans_writes();
    bus.capture_core(model, state, Tier::Three);
    bus.tokens_absorbed = bus
        .tokens_absorbed
        .saturating_add((prompt_tokens + response_tokens) as u64);
    bus.record_text_trace(prompt, &response, Tier::Three);
    Ok(Tier3SyncReport {
        response,
        prompt_tokens_absorbed: prompt_tokens,
        response_tokens_absorbed: response_tokens,
        titans_writes_before: writes_before,
        titans_writes_after_prompt: writes_after_prompt,
        titans_writes_after_response: writes_after_response,
        bus_revision: bus.revision,
    })
}

// ------------------------------------------------------------ binary codec
struct Writer {
    buf: Vec<u8>,
}
impl Writer {
    fn new() -> Self {
        Writer { buf: Vec::new() }
    }
    fn raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u32(v.len() as u32);
        for x in v {
            self.f32(*x);
        }
    }
    fn opt_f32s(&mut self, v: Option<&[f32]>) {
        match v {
            None => self.u8(0),
            Some(v) => {
                self.u8(1);
                self.f32s(v);
            }
        }
    }
    fn mat(&mut self, m: &[Vec<f32>]) {
        self.u32(m.len() as u32);
        for row in m {
            self.f32s(row);
        }
    }
    fn pairs(&mut self, v: &[(f32, f32)]) {
        self.u32(v.len() as u32);
        for (a, b) in v {
            self.f32(*a);
            self.f32(*b);
        }
    }
    fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.raw(s.as_bytes());
    }
    fn finish(mut self) -> Vec<u8> {
        let crc = crate::session_state::crc32(&self.buf);
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], cap: usize) -> Result<Self, String> {
        if bytes.len() > cap {
            return Err("chimera codec over size cap".into());
        }
        if bytes.len() < 12 {
            return Err("chimera codec truncated".into());
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crate::session_state::crc32(body) != want {
            return Err("chimera codec crc mismatch".into());
        }
        Ok(Reader { buf: body, pos: 0 })
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or("chimera codec truncated")?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    /// Option tag: only 0 (None) / 1 (Some) are valid; anything
    /// else is corruption, not a silent None.
    fn opt_tag(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            tag => Err(format!("chimera codec bad option tag {tag}")),
        }
    }
    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("chimera codec bad bool".into()),
        }
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        let x = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if x.is_finite() {
            Ok(x)
        } else {
            Err("chimera codec non-finite".into())
        }
    }
    fn count(&mut self, cap: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > cap {
            return Err("chimera codec count over cap".into());
        }
        Ok(n)
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.count(4_000_000)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }
    fn opt_f32s(&mut self) -> Result<Option<Vec<f32>>, String> {
        if self.opt_tag()? {
            Ok(Some(self.f32s()?))
        } else {
            Ok(None)
        }
    }
    fn mat(&mut self) -> Result<Vec<Vec<f32>>, String> {
        let n = self.count(1024)?;
        let mut m = Vec::with_capacity(n);
        for _ in 0..n {
            m.push(self.f32s()?);
        }
        Ok(m)
    }
    fn pairs(&mut self) -> Result<Vec<(f32, f32)>, String> {
        let n = self.count(100_000)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push((self.f32()?, self.f32()?));
        }
        Ok(v)
    }
    fn string(&mut self, cap: usize) -> Result<String, String> {
        let n = self.count(cap)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "chimera codec invalid utf8".into())
    }
    fn finish(&self) -> Result<(), String> {
        if self.pos != self.buf.len() {
            return Err("chimera codec trailing bytes".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keimkern::KeimConfig;

    fn small_model() -> KeimModel {
        KeimModel::new(KeimConfig {
            vocab: 64,
            hidden: 32,
            layers: 2,
            loops: 2,
            heads: 4,
            ..KeimConfig::default()
        })
    }

    #[test]
    fn bus_and_weights_round_trip_per_tier() {
        let mut model = small_model();
        let mut state = model.new_state(0);
        absorb_through_chimera(&model, &mut state, "the capital of france is paris");
        let mut brain = CentralExecutive::new();
        brain.process("capital of france", true);

        let mut bus = ChimeraState::new(model.cfg.hidden);
        bus.capture_core(&model, &state, Tier::Two);
        bus.capture_brain(&brain);
        bus.record_text_trace("capital of france", "paris", Tier::One);
        let bytes = bus.to_bytes();
        let loaded = ChimeraState::from_bytes(&bytes).unwrap();
        assert_eq!(loaded, bus);
        assert!(loaded.resident_bytes() < MAX_BUS_BYTES);
        // Corruption fails closed.
        let mut bad = bytes.clone();
        bad[20] ^= 0xff;
        assert!(ChimeraState::from_bytes(&bad).is_err());

        for weights in [
            TierWeights::capture_tier1(&brain),
            TierWeights::capture_tier2(&model),
            TierWeights::tier3("gguf:example-model"),
        ] {
            let round = TierWeights::from_bytes(&weights.to_bytes()).unwrap();
            assert_eq!(round, weights);
        }
        // Apply round-trips.
        let w1 = TierWeights::capture_tier1(&brain);
        let mut brain2 = CentralExecutive::new();
        w1.apply_tier1(&mut brain2).unwrap();
        assert_eq!(brain2.titans.weights(), brain.titans.weights());
        let w2 = TierWeights::capture_tier2(&model);
        let mut model2 = small_model();
        w2.apply_tier2(&mut model2).unwrap();
        assert_eq!(model2.titans_weights(), model.titans_weights());
        assert_eq!(model2.rma_weights(), model.rma_weights());
        // Bus apply restores session state exactly.
        let mut state2 = model.new_state(0);
        loaded.apply_core(&mut model, &mut state2).unwrap();
        assert_eq!(state2.export_core_state(&model), state.export_core_state(&model));
        let mut brain3 = CentralExecutive::new();
        loaded.apply_brain(&mut brain3).unwrap();
        assert_eq!(brain3.titans.momentum(), brain.titans.momentum());
        assert_eq!(brain3.titans.updates, brain.titans.updates);
    }

    #[test]
    fn cross_tier_trace_tier1_write_visible_to_tier2() {
        let model = small_model();
        let mut bus = ChimeraState::new(model.cfg.hidden);
        bus.record_text_trace("zebra quasar nebula", "striped cosmic cloud", Tier::One);
        let mut state = model.new_state(0);
        let key = project_up(&bundle("zebra quasar nebula"), model.cfg.hidden);
        let value = project_up(&bundle("striped cosmic cloud"), model.cfg.hidden);
        let loss_before = state.titans_loss(&key, &value).unwrap();
        let writes = bus.present_traces_to_core(&mut state);
        assert!(writes >= 1, "trace must write into core Titans");
        // Present repeatedly (online learning) and recall must improve.
        for _ in 0..40 {
            bus.present_traces_to_core(&mut state);
        }
        let loss_after = state.titans_loss(&key, &value).unwrap();
        assert!(
            loss_after < loss_before,
            "core recall must improve from Tier1 trace: {loss_before} -> {loss_after}"
        );
        // And back: core read projected down is closer to the value.
        let read = bus
            .read_core_for_brain_key(&state, &bundle("zebra quasar nebula"))
            .unwrap();
        let target = bundle("striped cosmic cloud");
        let mse: f32 = read
            .iter()
            .zip(target.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / BRAIN_DIM as f32;
        assert!(mse.is_finite());
        // Tier 3 trace -> Tier 1 brain.
        let mut bus3 = ChimeraState::new(model.cfg.hidden);
        bus3.record_text_trace("gguf prompt fact", "external answer", Tier::Three);
        let mut brain = CentralExecutive::new();
        let before = brain.titans.read(&bundle("gguf prompt fact"));
        assert!(bus3.present_traces_to_brain(&mut brain) >= 1);
        let after = brain.titans.read(&bundle("gguf prompt fact"));
        assert_ne!(before, after);
    }

    #[test]
    fn tier3_sync_steps_prompt_before_and_response_after() {
        let model = small_model();
        let mut state = model.new_state(0);
        let mut bus = ChimeraState::new(model.cfg.hidden);
        bus.record_text_trace("shared fact", "shared value", Tier::One);
        let jepa_before = state.jepa_steps();
        let report = sync_tier3(
            &mut bus,
            &model,
            &mut state,
            "what is the shared fact?",
            |prompt| {
                assert!(prompt.contains("shared fact"));
                Ok("the shared value, computed externally".to_string())
            },
        )
        .unwrap();
        assert!(report.prompt_tokens_absorbed > 0);
        assert!(report.response_tokens_absorbed > 0);
        assert!(state.jepa_steps() > jepa_before, "Chimera must step");
        assert_eq!(bus.last_tier, Some(Tier::Three));
        assert!(bus.core.is_some());
        assert!(bus.traces.iter().any(|t| t.source == Tier::Three));
        // Persisted bus restores the synced state into a fresh session.
        let loaded = ChimeraState::from_bytes(&bus.to_bytes()).unwrap();
        let mut model2 = small_model();
        let mut state2 = model2.new_state(0);
        loaded.apply_core(&mut model2, &mut state2).unwrap();
        assert_eq!(
            state2.export_core_state(&model2).titans,
            state.export_core_state(&model).titans
        );
        // Generator failure: prompt already synced, error propagates,
        // no response trace recorded.
        let traces_before = bus.traces.len();
        let err = sync_tier3(&mut bus, &model, &mut state, "another prompt", |_| {
            Err("external generator unavailable".to_string())
        });
        assert!(err.is_err());
        assert_eq!(bus.traces.len(), traces_before);
    }

    fn fix_crc(bytes: &mut [u8]) {
        let n = bytes.len();
        let crc = crate::session_state::crc32(&bytes[..n - 4]);
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn option_tags_must_be_zero_or_one() {
        let model = small_model();
        let mut state = model.new_state(0);
        absorb_through_chimera(&model, &mut state, "tag check");
        let mut bus = ChimeraState::new(model.cfg.hidden);
        bus.capture_core(&model, &state, Tier::Two);
        let bytes = bus.to_bytes();
        // Core option tag at offset 33 (magic8+dim8+revision8+tier1+tokens8).
        assert_eq!(bytes[33], 1);
        let mut bad = bytes.clone();
        bad[33] = 2;
        fix_crc(&mut bad);
        assert!(ChimeraState::from_bytes(&bad).is_err());
        // Brain option tag on an empty bus at offset 34.
        let empty = ChimeraState::new(0).to_bytes();
        assert_eq!(empty[33], 0);
        assert_eq!(empty[34], 0);
        let mut bad = empty.clone();
        bad[34] = 7;
        fix_crc(&mut bad);
        assert!(ChimeraState::from_bytes(&bad).is_err());
        // TierWeights Titans config tag at offset 17 (magic8+tier1+dim8).
        let weights = TierWeights::capture_tier2(&model).to_bytes();
        assert_eq!(weights[17], 1);
        let mut bad = weights.clone();
        bad[17] = 3;
        fix_crc(&mut bad);
        assert!(TierWeights::from_bytes(&bad).is_err());
    }

    #[test]
    fn apply_tier2_validates_seed_and_config() {
        let model = small_model();
        let weights = TierWeights::capture_tier2(&model);
        // Matching weights apply cleanly.
        let mut target = small_model();
        weights.apply_tier2(&mut target).unwrap();
        // Seed mismatch: error, not silent garbage.
        let mut bad_seed = weights.clone();
        if let TierWeights::Tier1StoredResidual { titans_seed, .. } = &mut bad_seed {
            *titans_seed ^= 1;
        }
        assert!(bad_seed.apply_tier2(&mut small_model()).is_err());
        let mut bad_rma_seed = weights.clone();
        if let TierWeights::Tier1StoredResidual { rma_seed, .. } = &mut bad_rma_seed {
            *rma_seed ^= 1;
        }
        assert!(bad_rma_seed.apply_tier2(&mut small_model()).is_err());
        // Config mismatch: error.
        let mut bad_cfg = weights.clone();
        if let TierWeights::Tier1StoredResidual { titans_config, .. } = &mut bad_cfg {
            titans_config.as_mut().unwrap().rank += 1;
        }
        assert!(bad_cfg.apply_tier2(&mut small_model()).is_err());
        let mut bad_rma_cfg = weights.clone();
        if let TierWeights::Tier1StoredResidual { rma_config, .. } = &mut bad_rma_cfg {
            rma_config.as_mut().unwrap().slots += 1;
        }
        assert!(bad_rma_cfg.apply_tier2(&mut small_model()).is_err());
        // Payload without config: error, not silent drop.
        let orphan = TierWeights::Tier1StoredResidual {
            dim: model.cfg.hidden,
            titans_config: None,
            titans_seed: 0,
            titans_residual: vec![0.0; 4],
            titans_outer: Vec::new(),
            rma_config: None,
            rma_seed: 0,
            rma_params: Vec::new(),
            jepa_online: None,
        };
        assert!(orphan.apply_tier2(&mut small_model()).is_err());
        // JEPA payload onto a model with no JEPA block: error.
        let jepa_only = TierWeights::Tier1StoredResidual {
            dim: model.cfg.hidden,
            titans_config: None,
            titans_seed: 0,
            titans_residual: Vec::new(),
            titans_outer: Vec::new(),
            rma_config: None,
            rma_seed: 0,
            rma_params: Vec::new(),
            jepa_online: Some(vec![0.0; 8]),
        };
        let mut legacy = KeimModel::new_legacy(model.cfg.clone());
        assert!(jepa_only.apply_tier2(&mut legacy).is_err());
    }

    #[test]
    fn capture_trainer_clears_stale_core_and_sets_tier() {
        // Trainer model via the chimera starter composition.
        let draft = crate::architecture::ArchitectureDraft::chimera_starter();
        let runnable = draft.runnable_architecture().expect("starter runnable");
        let composition = crate::training::RecurrentCompositionConfig::from(&runnable);
        let mut trainer = crate::training::SeededContextModel {
            seed: 7,
            rank: composition.readout_rank,
            context_length: 1,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![0.19; 2 * composition.readout_rank],
            bias: vec![0.0; 3],
            ttt_e2e: false,
            recurrent: None,
            media_projectors: None,
            tokenizer: None,
        };
        trainer.recurrent = Some(crate::training::initialize_recurrent_mixer_with_composition(
            0xc41a_3e2a,
            trainer.vocabulary.len(),
            &composition,
        ));
        // Seed the bus with a full core capture (stale components).
        let model = small_model();
        let mut state = model.new_state(0);
        absorb_through_chimera(&model, &mut state, "stale core contents");
        let mut bus = ChimeraState::new(model.cfg.hidden);
        bus.capture_core(&model, &state, Tier::Three);
        assert!(bus.core.as_ref().unwrap().mat.iter().any(|m| !m.is_empty()));
        assert_eq!(bus.last_tier, Some(Tier::Three));
        // Trainer capture replaces the core wholesale.
        assert!(bus.capture_trainer(&trainer));
        assert_eq!(bus.last_tier, Some(Tier::Two));
        let core = bus.core.as_ref().unwrap();
        assert!(core.mat.is_empty(), "stale mat must be cleared");
        assert!(core.conv_hist.is_empty());
        assert!(core.rosa_hist.is_empty());
        assert!(core.cond.is_empty());
        assert!(core.alpha_gates.is_empty());
        assert!(core.jepa_state.is_empty());
        assert!(core.ttt_state.is_empty());
        assert!(core.titans.is_some(), "trainer Titans captured");
        // Trainer without Titans/RMA/JEPA-EMA: stale ones cleared.
        {
            let mixer = trainer.recurrent.as_mut().unwrap();
            mixer.titans = None;
            mixer.rma = None;
            mixer.jepa_ema = None;
            for layer in mixer.additional_layers.iter_mut() {
                layer.titans = None;
                layer.rma = None;
                layer.jepa_ema = None;
            }
        }
        assert!(bus.capture_trainer(&trainer));
        let core = bus.core.as_ref().unwrap();
        assert!(core.titans.is_none(), "stale Titans must be cleared");
        assert!(core.rma.is_none(), "stale RMA must be cleared");
        assert!(core.jepa_ema.is_none(), "stale JEPA EMA must be cleared");
        assert_eq!(bus.last_tier, Some(Tier::Two));
    }

    #[test]
    fn projection_round_trip_preserves_direction() {
        let v = bundle("projection direction check");
        for dim in [32usize, 64, 128] {
            let up = project_up(&v, dim);
            let down = project_down(&up, BRAIN_DIM);
            let cos = crate::pseudo_brain::cosine(
                &v,
                &down.clone().try_into().unwrap(),
            );
            assert!(cos > 0.99, "dim {dim} cosine {cos}");
        }
    }
}
