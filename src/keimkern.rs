//! KeimKern core: trainable Procedurally Generated Seed AI with common byte/event
//! input and checkpoint-native BPE output/training compatibility.
//!
//! Native BPE remains the output vocabulary and legacy training target
//! (`crate::tokenizer::BpeTokenizer`, merges learned from training data only).
//! Migrated KEIMKRN6 inference uses a trainable shared byte/event encoder at
//! the model input boundary; this is not the full learned universal byte-BPE.
//!
//! Hierarchy (Stanley's design): the procedural seed core is the core; Chimera
//! recurrence layers live *inside* it. The Chimera stack in this core has six
//! heterogeneous components scheduled across effective (looped) layers:
//! State Matrix (Mamba-inspired, project-defined), LIV convolution (LFM2-style),
//! TTT-E2E Hidden State (RWKV-7-inspired fast-weight matrix,
//! prediction-error rank-one update), ROSA recurrence (RWKV-8-inspired 1-bit
//! suffix routes), Gated DeltaNet (gated delta-rule matrix state, q/k
//! normalization), and SuLoRA (routed subspace residual, shared seeded basis).
//! After that stack, an attention-free seeded SwiGLU Titans-style runtime
//! memory runs before causal JEPA. Its current bounded residual update is a
//! prototype: sequence-loss training uses a straight-through identity
//! derivative and does not update its seeded projection weights. All
//! components remain project-defined; matrix states are counted in
//! state_bytes_per_agent(). State carry across tokens is stop-gradient
//! (truncated BPTT through the fast-state update is not claimed); gradients
//! flow through each step's q/k/v/gate/eta/route-embedding paths, but do not
//! train the current Titans SwiGLU projections. Core learned projections are
//! parameterized as
//!
//! ```text
//! W = sum_k alpha[row,k] * B_k(seed)  +  U V^T  +  bias
//! ```
//!
//! where `B_k` are frozen ternary PRNG basis tiles. Gradients train
//! alpha / U / V / scales / gates — never seed search. At inference the basis
//! is generated row-by-row inside the matvec and discarded; no whole matrix is
//! materialized. A small hypernetwork conditioner maps a learned role latent
//! to per-layer gate-bias offsets and candidate scales only (never matrices).
//!
//! Embeddings are factorized: a token has a learned `emb_dim` code expanded by
//! a seeded ternary basis, so the embedding table cannot eat the RAM budget.
//!
//! Checkpoint = config + seeds + learned f32 payload (alpha/U/V/scales/...).
//! Logical generated weight count is reported separately from learned bytes.

use crate::architecture::TttHiddenStateConfig;
use crate::tokenizer::BpeTokenizer;
use crate::ttt_hidden_state::{TttHiddenStateGradients, TttHiddenStateMixer};
use crate::universal_tokenizer::{
    encode_common_text_for_chimera, ModelSpecialKind, ModelSpecialToken, ModelTokenIdentity,
    UniversalInputToken,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

// Cache only the lossless byte/event description of common inputs. This is
// deliberately not a cache of embeddings, activations, logits, or KV state.
const COMMON_EVENT_CACHE_MAX_ENTRIES: usize = 256;
const COMMON_EVENT_CACHE_MAX_BYTES: usize = 256 * 1024;
const COMMON_EVENT_MAPPING_VERSION: u64 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CommonEventCacheKey {
    representation_version: u64,
    mapping_version: u64,
    source_vocab_fingerprint: u64,
    source_token_id: Option<u32>,
    identity: Vec<u8>,
}

struct CommonEventCache {
    entries: Vec<(CommonEventCacheKey, Vec<(usize, Option<u8>)>, usize)>,
    bytes: usize,
}

impl CommonEventCache {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
        }
    }

    fn get_or_insert_with<F>(
        &mut self,
        key: CommonEventCacheKey,
        build: F,
    ) -> Vec<(usize, Option<u8>)>
    where
        F: FnOnce() -> Vec<(usize, Option<u8>)>,
    {
        if let Some(index) = self
            .entries
            .iter()
            .position(|(stored, _, _)| stored == &key)
        {
            let entry = self.entries.remove(index);
            let value = entry.1.clone();
            self.entries.push(entry);
            return value;
        }
        let value = build();
        let cost = key
            .identity
            .capacity()
            .saturating_add(
                value
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(usize, Option<u8>)>()),
            )
            .saturating_add(std::mem::size_of::<CommonEventCacheKey>())
            .saturating_add(std::mem::size_of::<usize>() * 3);
        if cost > COMMON_EVENT_CACHE_MAX_BYTES {
            return value;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= COMMON_EVENT_CACHE_MAX_ENTRIES
                || self.bytes.saturating_add(cost) > COMMON_EVENT_CACHE_MAX_BYTES)
        {
            let (_, _, old_cost) = self.entries.remove(0);
            self.bytes = self.bytes.saturating_sub(old_cost);
        }
        self.bytes += cost;
        self.entries.push((key, value.clone(), cost));
        value
    }
}

static COMMON_EVENT_CACHE: OnceLock<Mutex<CommonEventCache>> = OnceLock::new();

fn common_event_cache() -> &'static Mutex<CommonEventCache> {
    COMMON_EVENT_CACHE.get_or_init(|| Mutex::new(CommonEventCache::new()))
}

fn common_input_events(input: &UniversalInputToken) -> Vec<(usize, Option<u8>)> {
    let mut events = Vec::new();
    match input {
        UniversalInputToken::TextBytes(bytes) => {
            events.extend(bytes.iter().map(|byte| (*byte as usize, None)));
        }
        UniversalInputToken::ModelSpecial(token) => {
            let kind = match token.kind {
                ModelSpecialKind::Control => 0,
                ModelSpecialKind::EndOfGeneration => 1,
                ModelSpecialKind::ControlAndEndOfGeneration => 2,
            };
            events.push((512 + kind, None));
            events.extend(
                token
                    .model_fingerprint
                    .to_le_bytes()
                    .iter()
                    .map(|b| (517, Some(*b))),
            );
            events.extend(token.token_id.to_le_bytes().iter().map(|b| (517, Some(*b))));
        }
        UniversalInputToken::ModelToken(token) => {
            events.push((515, None));
            events.extend(
                token
                    .model_fingerprint
                    .to_le_bytes()
                    .iter()
                    .map(|b| (517, Some(*b))),
            );
            events.extend(token.token_id.to_le_bytes().iter().map(|b| (517, Some(*b))));
            events.extend(
                token
                    .raw_bytes
                    .iter()
                    .map(|byte| (256 + *byte as usize, None)),
            );
            events.push((516, None));
        }
    }
    events
}

// ---------------------------------------------------------------- RNG / hash
pub fn mix64(mut v: u64) -> u64 {
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 31)
}

#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(mix64(seed ^ 0x9e37_79b9_7f4a_7c15))
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }
    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn gauss(&mut self) -> f32 {
        // Box-Muller, one sample.
        let u1 = (self.f32() + 1e-6).min(1.0).ln();
        let u2 = self.f32() * std::f32::consts::TAU;
        (-2.0 * u1).sqrt() * u2.cos()
    }
}

/// Packed ternary basis: one 64-bit hash per 32 columns, 2 bits per value
/// mapped {-1,0,+1,0} (P(0)=1/2, E[v^2]=1/2). Counter-based: any tile can
/// be regenerated independently, in any order, then discarded. Packing makes
/// on-the-fly generation ~32x cheaper than hashing every weight.
#[inline]
pub fn basis_block(seed: u64, k: usize, row: usize, block: usize) -> u64 {
    let mut x = seed
        ^ (k as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ (row as u64).wrapping_mul(0xa076_1d64_78bd_642f)
        ^ (block as u64).wrapping_mul(0xe703_7ed1_a0b4_28db);
    x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    x
}
#[inline]
pub fn trit_from_bits(bits: u64) -> f32 {
    match bits & 3 {
        0 => -1.0,
        2 => 1.0,
        _ => 0.0,
    }
}
#[inline]
pub fn basis_trit(seed: u64, k: usize, row: usize, col: usize) -> f32 {
    trit_from_bits(basis_block(seed, k, row, col / 32) >> ((col % 32) * 2))
}

// ------------------------------------------------------------------- config
#[derive(Clone, Debug)]
pub struct KeimConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub basis_k: usize,
    pub rank: usize,
    pub emb_dim: usize,
    pub conv_width: usize,
    pub roles: usize,
    pub role_dim: usize,
    pub seed: u64,
    /// Looped Chimera: weight-tied block stack applied `loops` times per
    /// token (same seeds/alphas/residuals; learned payload and resident RAM
    /// do not grow with loops, compute does). Iteration differentiation via
    /// learned per-iteration conditioning offsets + input injection.
    pub loops: usize,
    pub heads: usize,
    /// Train with per-step randomized loop count in 1..=loops so inference
    /// loop count / adaptive halting can vary without hurting.
    pub random_loops: bool,
    /// Inference: exit loops early when latent delta norm < halt_threshold.
    pub adaptive_halting: bool,
    pub halt_threshold: f32,
    /// Dense baseline: same architecture, matrices stored learned-dense.
    /// Used only for matched-learned-payload comparison.
    pub dense: bool,
    /// Alpha-hypernetwork rank: 0 = gate-only conditioning (legacy).
    /// >0: role latent -> low-rank MLP -> per-projection/per-basis FiLM
    /// (gamma,beta) over alpha coefficients, zero-init identity.
    pub alpha_hyper_rank: usize,
}
impl Default for KeimConfig {
    fn default() -> Self {
        KeimConfig {
            vocab: 1024,
            hidden: 128,
            layers: 2,
            basis_k: 2,
            rank: 8,
            emb_dim: 16,
            conv_width: 4,
            roles: 4,
            loops: 2,
            heads: 4,
            random_loops: true,
            adaptive_halting: false,
            halt_threshold: 0.05,
            role_dim: 8,
            seed: 0x4b45_494d_4b45_524e, // "KEIMKERN"
            dense: false,
            alpha_hyper_rank: 0,
        }
    }
}

/// Number of procedural projections (3 comps x q/k/v/gate + router + head).
pub const ALPHA_SPECS: usize = 14;
/// Learned params in the alpha-hypernetwork generator (0 when disabled).
/// Layout: W1 [role_dim x R], b1 [R], W2 [R x 2*ALPHA_SPECS*basis_k],
/// b2 [2*ALPHA_SPECS*basis_k]. Low-rank factorization bounds payload:
/// e.g. role_dim=8,R=8,basis_k=8 -> 64+8+8*224+224 = 2088 params (8.4 KB),
/// vs per-role separate alphas at roles*rows*basis_k (100x+ larger).
pub fn alpha_hyper_param_count(cfg: &KeimConfig) -> usize {
    let r = cfg.alpha_hyper_rank;
    if r == 0 || cfg.dense {
        return 0;
    }
    let outs = 2 * ALPHA_SPECS * cfg.basis_k;
    cfg.role_dim * r + r + r * outs + outs
}

pub fn solve_linear(mut ata: Vec<Vec<f64>>, atw: Vec<f64>) -> Vec<f64> {
    let k = atw.len();
    let mut m: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            let mut r = ata[a].clone();
            r.push(atw[a]);
            r
        })
        .collect();
    let _ = &mut ata;
    for col in 0..k {
        let piv = (col..k)
            .max_by(|&a, &b| m[a][col].abs().partial_cmp(&m[b][col].abs()).unwrap())
            .unwrap();
        m.swap(col, piv);
        let d = m[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for j in col..=k {
            m[col][j] /= d;
        }
        for row in 0..k {
            if row != col {
                let f = m[row][col];
                for j in col..=k {
                    m[row][j] -= f * m[col][j];
                }
            }
        }
    }
    (0..k).map(|a| m[a][k]).collect()
}

// ------------------------------------------------------------- matrix specs
#[derive(Clone, Debug)]
struct MatSpec {
    rows: usize,
    cols: usize,
    seed: u64,
    gain: f32,
    /// offset of alpha[rows*basis_k] (procedural) or W[rows*cols] (dense)
    w_off: usize,
    u_off: usize, // rows*rank (procedural only)
    v_off: usize, // cols*rank (procedural only)
    b_off: usize, // rows
}
impl MatSpec {
    fn learned(&self, cfg: &KeimConfig) -> usize {
        if cfg.dense {
            self.rows * self.cols + self.rows
        } else {
            self.rows * cfg.basis_k + (self.rows + self.cols) * cfg.rank + self.rows
        }
    }
    fn logical(&self) -> usize {
        self.rows * self.cols
    }
}

pub const COMP_STATE_MATRIX: usize = 0;
pub const COMP_TTT: usize = 1;
pub const COMP_GATED_DELTA: usize = 2;
pub const COMP_ROSA_SULORA: usize = 3;
pub const SULORA_DIM: usize = 32;
pub const SULORA_EXPERTS: usize = 8;
pub const ROSA_CHANNELS: usize = 16;
pub const ROSA_PATTERNS: usize = 16;
pub const ROSA_CODE_DIM: usize = 8;
const TITANS_SURPRISE_THRESHOLD_DEFAULT: f32 = 0.02;
const TITANS_MOMENTUM_DECAY_BASE: f32 = 0.85;
const TITANS_WRITE_RATE: f32 = 0.015;

/// Common-input v1 has separate trainable rows for literal text bytes, opaque
/// model-token bytes, typed controls/EOG, and an empty opaque token.
pub const COMMON_INPUT_V1_ROWS: usize = 256 * 2 + 3 + 2 + 256;
pub const COMMON_INPUT_V1_VERSION: u64 = 1;
/// Legacy readout/checkpoints use only the saved native BPE vocabulary.
pub const COMMON_OUTPUT_NATIVE_BPE_VERSION: u64 = 1;
/// Online supervision can add virtual UTF-8 byte targets scored by the
/// persisted common text-byte embeddings; the saved dense BPE head is unchanged.
pub const COMMON_OUTPUT_BYTE_FALLBACK_VERSION: u64 = 2;
/// Generation additionally enables only byte rows observed as online targets.
pub const COMMON_OUTPUT_BYTE_GENERATION_VERSION: u64 = 3;
/// Generation enables every byte ID, including bytes never seen as targets.
pub const COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION: u64 = 4;
const ONLINE_TURN_MAX_COMMON_INPUT_BYTES: usize = 512;
const ONLINE_TURN_MAX_ANSWER_TOKENS: usize = 24;

#[derive(Clone, Debug)]
struct CommonInputEncoder {
    version: u64,
    output_representation_version: u64,
    embeddings: Vec<f32>,
    alignment_samples: usize,
    trained_bytes: usize,
    output_trained_bytes: [bool; 256],
}

/// Heterogeneous Chimera schedule across effective (looped) layers.
/// Default layers=2, loops=2 => eff 0..3 = StateMatrix, TTT, GatedDelta,
/// ROSA+SuLoRA, each preceded by LIV convolution. All six components are
/// present and trainable in the shipped configuration.
pub fn component_of(eff_layer: usize) -> usize {
    eff_layer % 4
}
pub fn component_name(comp: usize) -> &'static str {
    match comp {
        COMP_STATE_MATRIX => "StateMatrix",
        COMP_TTT => "TTT-E2E-HiddenState",
        COMP_GATED_DELTA => "GatedDeltaNet",
        _ => "ROSA+SuLoRA",
    }
}

fn jepa_parameter_count(hidden: usize) -> usize {
    let hid = hidden.saturating_mul(2);
    let input = hidden.saturating_mul(2);
    hid.saturating_mul(input)
        .saturating_add(hid)
        .saturating_add(hidden.saturating_mul(hid))
        .saturating_add(hidden)
}

#[derive(Clone, Debug)]
struct CompSpec {
    q: MatSpec,
    k: MatSpec,
    v: MatSpec,
    gate: MatSpec, // 2 rows: decay, write/beta
}
#[derive(Clone)]
pub struct KeimModel {
    pub cfg: KeimConfig,
    pub tokenizer: Option<BpeTokenizer>,
    pub params: Vec<f32>,
    comps: Vec<CompSpec>, // StateMatrix, TTT, GatedDeltaNet
    router: MatSpec,      // SuLoRA router: SULORA_EXPERTS x hidden
    head: MatSpec,
    conv_off: usize,
    norm_off: usize,
    rosa_off: usize,       // ROSA_CHANNELS*ROSA_PATTERNS*ROSA_CODE_DIM codes
    sulora_off: usize,     // SULORA_EXPERTS*SULORA_DIM expert scales
    comp_scale_off: usize, // 4 residual scales
    eta_off: usize,        // TTT eta raw (trainable bounded eta)
    emb_off: usize,
    emb_scale_off: usize,
    role_off: usize,
    hyper_off: usize,
    iter_off: usize,
    alpha_hyper_off: usize,
    /// Appended causal JEPA predictor parameters; None for legacy checkpoint
    /// instances loaded from KEIMKRN2/KEIMKRN3.
    jepa_off: Option<usize>,
    jepa_training_steps: u64,
    /// Existing trainable TTT-E2E Hidden State mixer used by the staged
    /// trainer, now shared by this serving/training path as well.
    ttt_hidden_state: Option<TttHiddenStateMixer>,
    ttt_e2e_training_steps: u64,
    /// Versioned byte/event ingress adapter. Kept outside the legacy dense
    /// parameter prefix so KEIMKRN2–5 layouts remain byte-for-byte compatible.
    common_input_encoder: Option<CommonInputEncoder>,
    /// Enabled only for the Tier 2 seeded backend; raw Tier 3 GGUF bridges
    /// keep recurrence synchronization but do not consume seed-generated MAL weights.
    titans_mal_enabled: bool,
    pub logical_weights: usize,
}

struct Layout {
    next: usize,
}
impl Layout {
    fn take(&mut self, n: usize) -> usize {
        let o = self.next;
        self.next += n;
        o
    }
}

impl KeimModel {
    pub fn new(cfg: KeimConfig) -> Self {
        Self::new_with_components(cfg, true, true)
    }

    /// Construct the pre-JEPA/pre-TTT-E2E layout for compatibility tools and tests.
    pub fn new_legacy(cfg: KeimConfig) -> Self {
        Self::new_with_components(cfg, false, false)
    }

    pub(crate) fn new_with_components(
        cfg: KeimConfig,
        with_jepa: bool,
        with_ttt_e2e: bool,
    ) -> Self {
        let h = cfg.hidden;
        let mut lay = Layout { next: 0 };
        let mut logical = 0usize;
        let mut mk = |lay: &mut Layout, rows: usize, cols: usize, salt: u64, gain: f32| {
            let spec = MatSpec {
                rows,
                cols,
                seed: cfg.seed ^ salt,
                gain,
                w_off: lay.take(if cfg.dense {
                    rows * cols
                } else {
                    rows * cfg.basis_k
                }),
                u_off: lay.take(if cfg.dense { 0 } else { rows * cfg.rank }),
                v_off: lay.take(if cfg.dense { 0 } else { cols * cfg.rank }),
                b_off: lay.take(rows),
            };
            logical += spec.logical();
            spec
        };
        let mut comps = Vec::new();
        for c in 0..3 {
            let s = (c as u64 + 1) * 0x1000;
            comps.push(CompSpec {
                q: mk(&mut lay, h, h, s + 1, 1.0),
                k: mk(&mut lay, h, h, s + 2, 1.0),
                v: mk(&mut lay, h, h, s + 3, 1.0),
                gate: mk(&mut lay, 2, h, s + 4, 0.5),
            });
        }
        let router = mk(&mut lay, SULORA_EXPERTS, h, 0x5010, 0.5);
        let head = mk(&mut lay, cfg.vocab, h, 0xbeef, 1.0);
        logical += cfg.vocab * cfg.emb_dim; // embedding expansion basis (logical)
        let conv_off = lay.take(h * cfg.conv_width);
        let norm_off = lay.take(h);
        let rosa_off = lay.take(ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM);
        let sulora_off = lay.take(SULORA_EXPERTS * SULORA_DIM);
        let comp_scale_off = lay.take(4);
        let eta_off = lay.take(1);
        logical += SULORA_DIM * h + ROSA_CHANNELS * ROSA_PATTERNS * h; // seeded bases (logical)
        let emb_off = lay.take(cfg.vocab * cfg.emb_dim);
        let emb_scale_off = lay.take(h);
        let role_off = lay.take(cfg.roles * cfg.role_dim);
        let hyper_off = lay.take(cfg.role_dim * 2 * cfg.layers + 2 * cfg.layers);
        let iter_off = lay.take(MAX_LOOPS * 2 * cfg.layers);
        let alpha_hyper_off = lay.take(alpha_hyper_param_count(&cfg));
        let jepa_off = if with_jepa {
            logical += jepa_parameter_count(h);
            Some(lay.take(jepa_parameter_count(h)))
        } else {
            None
        };
        let ttt_hidden_state = with_ttt_e2e.then(|| {
            TttHiddenStateMixer::new(
                cfg.seed ^ 0x4b45_494d_5454_5445,
                h,
                h,
                TttHiddenStateConfig::default(),
            )
        });
        logical += ttt_hidden_state
            .as_ref()
            .map_or(0, TttHiddenStateMixer::parameter_count);
        let n = lay.next;
        let mut model = KeimModel {
            cfg,
            tokenizer: None,
            params: vec![0.0; n],
            comps,
            router,
            head,
            conv_off,
            norm_off,
            rosa_off,
            sulora_off,
            comp_scale_off,
            eta_off,
            emb_off,
            emb_scale_off,
            role_off,
            hyper_off,
            iter_off,
            alpha_hyper_off,
            jepa_off,
            jepa_training_steps: 0,
            ttt_hidden_state,
            ttt_e2e_training_steps: 0,
            common_input_encoder: None,
            titans_mal_enabled: true,
            logical_weights: logical,
        };
        model.init_params();
        if model.jepa_off.is_some() {
            model.init_jepa_params();
        }
        model
    }

    pub fn jepa_enabled(&self) -> bool {
        self.jepa_off.is_some()
    }

    pub fn jepa_training_steps(&self) -> u64 {
        self.jepa_training_steps
    }

    pub fn ttt_e2e_enabled(&self) -> bool {
        self.ttt_hidden_state.is_some()
    }

    pub fn ttt_e2e_training_steps(&self) -> u64 {
        self.ttt_e2e_training_steps
    }

    pub fn titans_mal_enabled(&self) -> bool {
        self.titans_mal_enabled
    }

    /// Set the runtime tier boundary. Tier 3 may synchronize recurrent state,
    /// but it must not execute the Tier 2 seed-generated Titans projections.
    pub fn set_titans_mal_enabled(&mut self, enabled: bool) {
        self.titans_mal_enabled = enabled;
    }

    pub fn common_input_version(&self) -> Option<u64> {
        self.common_input_encoder
            .as_ref()
            .map(|encoder| encoder.version)
    }

    pub fn common_output_representation_version(&self) -> Option<u64> {
        self.common_input_encoder
            .as_ref()
            .map(|encoder| encoder.output_representation_version)
    }

    pub fn common_output_generation_enabled(&self) -> bool {
        self.common_input_encoder.as_ref().is_some_and(|encoder| {
            match encoder.output_representation_version {
                COMMON_OUTPUT_BYTE_GENERATION_VERSION => {
                    encoder.output_trained_bytes.iter().any(|&trained| trained)
                }
                COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION => true,
                _ => false,
            }
        })
    }

    pub fn common_output_generation_representation(&self) -> &'static str {
        match self.common_output_representation_version() {
            Some(COMMON_OUTPUT_BYTE_GENERATION_VERSION)
                if self.common_output_generation_enabled() =>
            {
                "checkpoint-native-bpe-v1+trained-common-byte-fallback-v3"
            }
            Some(COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION)
                if self.common_output_generation_enabled() =>
            {
                "checkpoint-native-bpe-v1+unrestricted-common-byte-fallback-v4"
            }
            _ => "checkpoint-native-bpe-v1",
        }
    }

    fn common_output_byte_is_available(&self, byte: usize) -> bool {
        if byte >= 256 || !self.common_output_generation_enabled() {
            return false;
        }
        self.common_input_encoder.as_ref().is_some_and(|encoder| {
            encoder.output_representation_version
                == COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION
                || (encoder.output_representation_version == COMMON_OUTPUT_BYTE_GENERATION_VERSION
                    && encoder.output_trained_bytes[byte])
        })
    }

    pub fn common_input_alignment_samples(&self) -> usize {
        self.common_input_encoder
            .as_ref()
            .map_or(0, |encoder| encoder.alignment_samples)
    }

    /// Migrate a legacy BPE checkpoint to the versioned common byte/event
    /// ingress. Byte rows are fitted to the checkpoint's own learned token
    /// embeddings; the native BPE output vocabulary/head remains explicit and
    /// unchanged in v1. Existing v1 encoders are preserved; this method only
    /// initializes the encoder when migrating a legacy checkpoint.
    pub fn enable_common_input_v1(
        &mut self,
        epochs: usize,
        learning_rate: f32,
    ) -> Result<(), String> {
        if self.common_input_encoder.is_some() {
            return Ok(());
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err("common-input alignment learning rate must be finite and positive".into());
        }
        let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
            "common-input migration requires the checkpoint's BPE tokenizer".to_string()
        })?;
        let hidden = self.cfg.hidden;
        let mut samples: Vec<(Vec<(usize, f32)>, Vec<f32>)> = Vec::new();
        let mut seen_bytes = [false; 256];
        for (token_id, piece) in tokenizer.vocabulary().iter().enumerate().skip(1) {
            if piece.is_empty() {
                continue;
            }
            let bytes = piece.as_bytes();
            let mut counts = [0u16; 256];
            for &byte in bytes {
                counts[byte as usize] = counts[byte as usize].saturating_add(1);
                seen_bytes[byte as usize] = true;
            }
            let length = bytes.len() as f32;
            let features = counts
                .iter()
                .enumerate()
                .filter_map(|(byte, &count)| (count > 0).then_some((byte, count as f32 / length)))
                .collect();
            if let Some(target) = self.token_embedding(token_id) {
                samples.push((features, target));
            }
        }
        if samples.is_empty() {
            return Err("checkpoint BPE vocabulary has no usable byte alignment samples".into());
        }

        let mut rows = vec![0.0f32; COMMON_INPUT_V1_ROWS * hidden];
        let mut byte_counts = [0usize; 256];
        // Use exact single-byte/native-piece matches as stable initial anchors.
        for (token_id, piece) in tokenizer.vocabulary().iter().enumerate().skip(1) {
            if piece.len() == 1 {
                let byte = piece.as_bytes()[0] as usize;
                if let Some(target) = self.token_embedding(token_id) {
                    rows[byte * hidden..(byte + 1) * hidden].copy_from_slice(&target);
                    byte_counts[byte] += 1;
                }
            }
        }
        let mut mean_target = vec![0.0f32; hidden];
        for (_, target) in &samples {
            for (mean, value) in mean_target.iter_mut().zip(target) {
                *mean += value / samples.len() as f32;
            }
        }
        for byte in 0..256 {
            if byte_counts[byte] == 0 {
                rows[byte * hidden..(byte + 1) * hidden].copy_from_slice(&mean_target);
            }
        }

        let rate = learning_rate.clamp(1.0e-5, 1.0);
        for _ in 0..epochs.max(1).min(512) {
            let mut gradient = vec![0.0f32; 256 * hidden];
            let scale = 2.0 / samples.len() as f32;
            for (features, target) in &samples {
                let mut predicted = vec![0.0f32; hidden];
                for &(byte, weight) in features {
                    let row = &rows[byte * hidden..(byte + 1) * hidden];
                    for dim in 0..hidden {
                        predicted[dim] += row[dim] * weight;
                    }
                }
                for &(byte, weight) in features {
                    let offset = byte * hidden;
                    for dim in 0..hidden {
                        gradient[offset + dim] += (predicted[dim] - target[dim]) * weight * scale;
                    }
                }
            }
            for (parameter, grad) in rows[..256 * hidden].iter_mut().zip(gradient) {
                *parameter -= rate * grad;
            }
        }

        // Opaque bytes have their own trainable rows. Identity bytes encode
        // the exact source fingerprint/token ID; marker and typed-event rows
        // preserve token boundaries and control/EOG semantics.
        let (source_rows, destination_rows) = rows.split_at_mut(256 * hidden);
        destination_rows[..256 * hidden].copy_from_slice(source_rows);
        for identity_byte in 0..256 {
            let source = identity_byte * hidden;
            let target = (517 + identity_byte) * hidden;
            for dim in 0..hidden {
                let phase = ((identity_byte + 1) * (dim + 3)) as f32;
                rows[target + dim] = rows[source + dim] * 0.25 + phase.sin() * 0.01;
            }
        }
        let mut mean_byte = vec![0.0f32; hidden];
        for byte in 0..256 {
            for dim in 0..hidden {
                mean_byte[dim] += rows[byte * hidden + dim] / 256.0;
            }
        }
        for kind in 0..3 {
            let offset = (512 + kind) * hidden;
            for dim in 0..hidden {
                let phase = ((kind + 1) * (dim + 1)) as f32;
                rows[offset + dim] = mean_byte[dim] + phase.sin() * 0.02;
            }
        }
        for marker in [515usize, 516] {
            let offset = marker * hidden;
            for dim in 0..hidden {
                rows[offset + dim] = mean_byte[dim] + ((marker + dim) as f32).cos() * 0.01;
            }
        }
        self.common_input_encoder = Some(CommonInputEncoder {
            version: COMMON_INPUT_V1_VERSION,
            output_representation_version: COMMON_OUTPUT_NATIVE_BPE_VERSION,
            embeddings: rows,
            alignment_samples: samples.len(),
            trained_bytes: seen_bytes.iter().filter(|&&seen| seen).count(),
            output_trained_bytes: [false; 256],
        });
        Ok(())
    }

    /// Enable lossless virtual byte targets for post-answer BPTT. The byte
    /// readout reuses persisted common text-byte embeddings, so this changes no
    /// dense parameter offsets or native BPE token IDs. Version-1 checkpoints
    /// remain loadable and are upgraded only when online training uses it.
    pub fn enable_common_output_byte_fallback_v2(&mut self) -> Result<(), String> {
        let encoder = self.common_input_encoder.as_mut().ok_or_else(|| {
            "common byte-output fallback requires the persisted common input encoder".to_string()
        })?;
        match encoder.output_representation_version {
            COMMON_OUTPUT_NATIVE_BPE_VERSION => {
                encoder.output_representation_version = COMMON_OUTPUT_BYTE_FALLBACK_VERSION;
                Ok(())
            }
            COMMON_OUTPUT_BYTE_FALLBACK_VERSION
            | COMMON_OUTPUT_BYTE_GENERATION_VERSION
            | COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION => Ok(()),
            other => Err(format!(
                "unsupported common output representation version {other}"
            )),
        }
    }

    fn record_common_output_fallback_targets(&mut self, targets: &[u32]) {
        let vocab = self.cfg.vocab;
        let Some(encoder) = self.common_input_encoder.as_mut() else {
            return;
        };
        let mut recorded = false;
        for &target in targets {
            let target = target as usize;
            if let Some(byte) = target.checked_sub(vocab).filter(|&byte| byte < 256) {
                encoder.output_trained_bytes[byte] = true;
                recorded = true;
            }
        }
        if recorded {
            encoder.output_representation_version =
                COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION;
        }
    }

    /// Return a mean-composed common input vector for alignment diagnostics.
    /// Production stepping uses each byte/event in sequence via
    /// `step_common_input`, not this pooled diagnostic vector.
    pub fn common_input_embedding(&self, input: &UniversalInputToken) -> Option<Vec<f32>> {
        let encoder = self.common_input_encoder.as_ref()?;
        let hidden = self.cfg.hidden;
        let mut row_ids = Vec::new();
        match input {
            UniversalInputToken::TextBytes(bytes) => {
                row_ids.extend(bytes.iter().map(|byte| *byte as usize));
            }
            UniversalInputToken::ModelSpecial(token) => {
                let kind = match token.kind {
                    ModelSpecialKind::Control => 0,
                    ModelSpecialKind::EndOfGeneration => 1,
                    ModelSpecialKind::ControlAndEndOfGeneration => 2,
                };
                row_ids.push(512 + kind);
                row_ids.extend(
                    token
                        .model_fingerprint
                        .to_le_bytes()
                        .iter()
                        .map(|b| 517 + *b as usize),
                );
                row_ids.extend(
                    token
                        .token_id
                        .to_le_bytes()
                        .iter()
                        .map(|b| 517 + *b as usize),
                );
            }
            UniversalInputToken::ModelToken(token) => {
                row_ids.push(515);
                row_ids.extend(
                    token
                        .model_fingerprint
                        .to_le_bytes()
                        .iter()
                        .map(|b| 517 + *b as usize),
                );
                row_ids.extend(
                    token
                        .token_id
                        .to_le_bytes()
                        .iter()
                        .map(|b| 517 + *b as usize),
                );
                row_ids.extend(token.raw_bytes.iter().map(|byte| 256 + *byte as usize));
                row_ids.push(516);
            }
        }
        if row_ids.is_empty() {
            return None;
        }
        let mut embedding = vec![0.0f32; hidden];
        for row_id in &row_ids {
            let row = &encoder.embeddings[row_id * hidden..(row_id + 1) * hidden];
            for (out, value) in embedding.iter_mut().zip(row) {
                *out += value / row_ids.len() as f32;
            }
        }
        Some(embedding)
    }

    /// Feed a typed common token into Chimera. Literal text is expanded to
    /// individual UTF-8 bytes; controls/EOG stay typed; opaque tokens retain
    /// their exact source identity and raw bytes as marked events.
    pub fn step_common_input(
        &self,
        state: &mut KeimState,
        input: &UniversalInputToken,
    ) -> Result<Vec<f32>, String> {
        self.step_common_input_with_hidden(state, input)
            .map(|(logits, _)| logits)
    }

    /// As `step_common_input`, but also returns the final recurrent hidden
    /// vector for cross-backend logit fusion. Each byte/event still passes
    /// individually through the same shared Chimera recurrence.
    pub fn step_common_input_with_hidden(
        &self,
        state: &mut KeimState,
        input: &UniversalInputToken,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.step_common_input_with_hidden_mode(state, input, true)
    }

    fn step_common_input_with_hidden_mode(
        &self,
        state: &mut KeimState,
        input: &UniversalInputToken,
        apply_titans: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let encoder = self
            .common_input_encoder
            .as_ref()
            .ok_or_else(|| "checkpoint has not been migrated to common-input v1".to_string())?;
        let hidden = self.cfg.hidden;
        let (source_vocab_fingerprint, source_token_id, identity) = match input {
            UniversalInputToken::TextBytes(bytes) => (0x434f_4d4d_4f4e_4259, None, {
                let mut identity = Vec::with_capacity(bytes.len() + 1);
                identity.push(0);
                identity.extend_from_slice(bytes);
                identity
            }),
            UniversalInputToken::ModelSpecial(token) => {
                let kind = match token.kind {
                    ModelSpecialKind::Control => 0,
                    ModelSpecialKind::EndOfGeneration => 1,
                    ModelSpecialKind::ControlAndEndOfGeneration => 2,
                };
                let mut identity = vec![1, kind];
                identity.extend_from_slice(&token.model_fingerprint.to_le_bytes());
                identity.extend_from_slice(&token.token_id.to_le_bytes());
                (token.model_fingerprint, Some(token.token_id), identity)
            }
            UniversalInputToken::ModelToken(token) => {
                let mut identity = vec![2];
                identity.extend_from_slice(&token.model_fingerprint.to_le_bytes());
                identity.extend_from_slice(&token.token_id.to_le_bytes());
                identity.extend_from_slice(&token.raw_bytes);
                (token.model_fingerprint, Some(token.token_id), identity)
            }
        };
        let key = CommonEventCacheKey {
            representation_version: encoder.version,
            mapping_version: COMMON_EVENT_MAPPING_VERSION,
            source_vocab_fingerprint,
            source_token_id,
            identity,
        };
        // On a poisoned lock, preserve correctness by taking the inner cache;
        // this cache is an optimization and the CPU path remains authoritative.
        let events = common_event_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_or_insert_with(key, || common_input_events(input));
        if events.is_empty() {
            return Err("empty common input has no event to step".into());
        }
        let mut logits = Vec::new();
        let mut hidden_state = Vec::new();
        for (row_id, identity_byte) in events {
            let row_id = row_id + identity_byte.map_or(0, usize::from);
            let start = row_id
                .checked_mul(hidden)
                .ok_or_else(|| "common input row offset overflow".to_string())?;
            let end = start
                .checked_add(hidden)
                .filter(|&end| end <= encoder.embeddings.len())
                .ok_or_else(|| "common input row is outside the v1 encoder".to_string())?;
            (logits, hidden_state) = self.step_embedding_with_hidden_mode(
                state,
                &encoder.embeddings[start..end],
                apply_titans,
            );
        }
        Ok((logits, hidden_state))
    }

    fn generation_logits_with_byte_fallback(
        &self,
        mut logits: Vec<f32>,
        hidden_state: &[f32],
    ) -> Vec<f32> {
        if !self.common_output_generation_enabled() {
            return logits;
        }
        let encoder = self
            .common_input_encoder
            .as_ref()
            .expect("generation byte fallback requires the common input encoder");
        let hidden = self.cfg.hidden;
        let mut byte_logits = vec![f32::NEG_INFINITY; 256];
        for (byte, logit) in byte_logits.iter_mut().enumerate() {
            if encoder.output_representation_version
                == COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION
                || encoder.output_trained_bytes[byte]
            {
                let start = byte * hidden;
                *logit = encoder.embeddings[start..start + hidden]
                    .iter()
                    .zip(hidden_state)
                    .map(|(weight, activation)| weight * activation)
                    .sum();
            }
        }
        logits.extend(byte_logits);
        logits
    }

    pub fn absorb_common_text(&self, state: &mut KeimState, text: &str) -> Result<usize, String> {
        let input = UniversalInputToken::TextBytes(text.as_bytes().to_vec());
        if self.common_input_encoder.is_some() {
            self.step_common_input_with_hidden_mode(state, &input, false)?;
            return Ok(text.len());
        }
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| "checkpoint has no BPE tokenizer".to_string())?;
        let ids = encode_common_text_for_chimera(tokenizer, text)?;
        for id in &ids {
            let mut embedding = vec![0.0; self.cfg.hidden];
            self.embed(*id, &mut embedding);
            self.step_embedding_with_hidden_mode(state, &embedding, false);
        }
        Ok(ids.len())
    }

    /// Add any missing JEPA predictor and TTT-E2E Hidden State components to
    /// a KEIMKRN2/3/4 model while preserving its existing parameter prefix
    /// and tokenizer. The returned model must be jointly trained before the
    /// combined API will serve it.
    pub fn upgrade_for_chimera_training(self) -> Result<Self, String> {
        if self.ttt_e2e_enabled() {
            return Err("model already contains the TTT-E2E Hidden State slice".into());
        }
        let source_param_len = self.params.len();
        let mut upgraded = Self::new_with_components(self.cfg.clone(), true, true);
        if source_param_len > upgraded.params.len()
            || (!self.jepa_enabled() && upgraded.jepa_off != Some(source_param_len))
            || (self.jepa_enabled() && upgraded.params.len() != source_param_len)
        {
            return Err("source and JEPA/TTT-E2E parameter layouts are incompatible".into());
        }
        upgraded.params[..source_param_len].copy_from_slice(&self.params);
        upgraded.tokenizer = self.tokenizer;
        upgraded.jepa_training_steps = self.jepa_training_steps;
        upgraded.enable_common_input_v1(32, 0.03)?;
        Ok(upgraded)
    }

    /// Compatibility name for callers that previously upgraded JEPA-only
    /// checkpoints; this now adds the shared TTT-E2E slice too.
    pub fn upgrade_for_jepa_training(self) -> Result<Self, String> {
        self.upgrade_for_chimera_training()
    }

    /// Actual runtime order for this checkpoint. Each effective legacy
    /// recurrence block is preceded by the causal LIV convolution; the
    /// TTT-E2E Hidden State and JEPA layers follow before the seeded readout.
    pub fn runtime_layer_order(&self) -> Vec<&'static str> {
        let mut order = Vec::with_capacity(self.effective_layers() * 2 + 4);
        for effective_layer in 0..self.effective_layers() {
            order.push("LIV causal convolution");
            order.push(component_name(component_of(effective_layer)));
        }
        if self.ttt_e2e_enabled() {
            order.push("TTT-E2E Hidden State (trainable fast-state recurrence)");
        }
        if self.titans_mal_enabled {
            order.push("Titans MAL (seeded SwiGLU; bounded test-time residual)");
        }
        if self.jepa_enabled() {
            order.push("JEPA StatePredictor (causal latent residual)");
        }
        order.push("procedural ternary output readout");
        order
    }

    fn jepa_offsets(&self) -> Option<(usize, usize, usize, usize, usize)> {
        let off = self.jepa_off?;
        let h = self.cfg.hidden;
        let hid = h.saturating_mul(2);
        let in_dim = h.saturating_mul(2);
        let b1 = off + hid * in_dim;
        let w2 = b1 + hid;
        let b2 = w2 + h * hid;
        Some((off, b1, w2, b2, hid))
    }

    fn init_jepa_params(&mut self) {
        let Some((w1, b1, w2, b2, hid)) = self.jepa_offsets() else {
            return;
        };
        let h = self.cfg.hidden;
        let predictor = crate::jepa::StatePredictor::new(
            h,
            h,
            hid,
            false,
            self.cfg.seed ^ crate::jepa::STATE_PREDICTOR_SEED_SALT,
        );
        self.params[w1..b1].copy_from_slice(&predictor.w1);
        self.params[b1..w2].copy_from_slice(&predictor.b1);
        self.params[w2..b2].copy_from_slice(&predictor.w2);
        self.params[b2..b2 + h].copy_from_slice(&predictor.b2);
    }

    fn jepa_forward(&self, state: &[f32], input: &[f32]) -> Option<(Vec<f32>, Vec<f32>)> {
        let (w1, b1, w2, b2, hid) = self.jepa_offsets()?;
        let h = self.cfg.hidden;
        let mut hidden = vec![0.0; hid];
        let mut output = vec![0.0; h];
        crate::jepa::state_predictor_forward_into(
            h,
            h,
            hid,
            false,
            &self.params[w1..b1],
            &self.params[b1..w2],
            &self.params[w2..b2],
            &self.params[b2..b2 + h],
            state,
            input,
            &mut hidden,
            &mut output,
        );
        Some((output, hidden))
    }

    fn init_params(&mut self) {
        let cfg = self.cfg.clone();
        let mut rng = Rng::new(cfg.seed ^ 0x1a17);
        let specs = self.all_specs();
        for spec in &specs {
            if cfg.dense {
                let scale = spec.gain / (spec.cols as f32).sqrt();
                for i in 0..spec.rows * spec.cols {
                    self.params[spec.w_off + i] = rng.gauss() * scale;
                }
            } else {
                // alpha[row,0] carries the initial random projection; other
                // basis coefficients start small so training can mix bases.
                let base = spec.gain / (spec.cols as f32).sqrt() * 1.41; // E[trit^2]=1/2
                for r in 0..spec.rows {
                    for k in 0..cfg.basis_k {
                        self.params[spec.w_off + r * cfg.basis_k + k] = if k == 0 {
                            base * (1.0 + 0.1 * rng.gauss())
                        } else {
                            base * 0.15 * rng.gauss()
                        };
                    }
                }
                for i in 0..spec.rows * cfg.rank {
                    self.params[spec.u_off + i] = rng.gauss() * 0.01;
                }
                for i in 0..spec.cols * cfg.rank {
                    self.params[spec.v_off + i] = rng.gauss() * 0.01;
                }
            }
        }
        // Decay gate bias: start retaining matrix state; write gate neutral.
        for comp in &self.comps {
            self.params[comp.gate.b_off] = 1.0;
            self.params[comp.gate.b_off + 1] = 0.0;
        }
        for i in 0..cfg.hidden {
            self.params[self.norm_off + i] = 1.0;
        }
        for c in 0..cfg.hidden {
            for s_ in 0..cfg.conv_width {
                self.params[self.conv_off + c * cfg.conv_width + s_] =
                    if s_ == 0 { 0.25 } else { 0.02 * rng.gauss() };
            }
        }
        for i in 0..ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM {
            self.params[self.rosa_off + i] = rng.gauss() * 0.1;
        }
        for i in 0..SULORA_EXPERTS * SULORA_DIM {
            self.params[self.sulora_off + i] = rng.gauss() * 0.1;
        }
        for i in 0..4 {
            self.params[self.comp_scale_off + i] = 0.5;
        }
        self.params[self.eta_off] = 0.0; // eta = 0.25*sigmoid(0) = 0.125
        for i in 0..cfg.vocab * cfg.emb_dim {
            self.params[self.emb_off + i] = rng.gauss() * 0.5;
        }
        for i in 0..cfg.hidden {
            self.params[self.emb_scale_off + i] = 1.0 / (cfg.emb_dim as f32).sqrt() * 1.41;
        }
        for i in 0..cfg.roles * cfg.role_dim {
            self.params[self.role_off + i] = rng.gauss() * 0.3;
        }
        // Hypernetwork starts at zero output (identity conditioning).
        // Alpha-hypernetwork: W1 small random, W2/biases zero => gamma=1,
        // beta=0 at init, so enabling it preserves existing behavior.
        if cfg.alpha_hyper_rank > 0 {
            let r = cfg.alpha_hyper_rank;
            for i in 0..cfg.role_dim * r {
                self.params[self.alpha_hyper_off + i] = rng.gauss() * 0.3;
            }
        }
    }

    pub fn learned_params(&self) -> usize {
        self.params.len()
            + self
                .ttt_hidden_state
                .as_ref()
                .map_or(0, TttHiddenStateMixer::parameter_count)
    }
    pub fn learned_bytes(&self) -> usize {
        self.learned_params() * 4
    }

    fn all_specs(&self) -> Vec<MatSpec> {
        // Order: [SM q,k,v,gate, TTT q,k,v,gate, GDN q,k,v,gate, router, head]
        let mut specs: Vec<MatSpec> = self
            .comps
            .iter()
            .flat_map(|c| [c.q.clone(), c.k.clone(), c.v.clone(), c.gate.clone()])
            .collect();
        specs.push(self.router.clone());
        specs.push(self.head.clone());
        specs
    }

    pub fn d_head(&self) -> usize {
        self.cfg.hidden / self.cfg.heads.max(1)
    }
    /// Per-agent recurrent state bytes (matrix/conv/ROSA/JEPA/TTT/Titans
    /// history). Weights are shared across agents; this is per-agent cost.
    pub fn state_bytes_per_agent(&self) -> usize {
        let dh = self.d_head();
        let mut total = 0usize;
        for e in 0..self.effective_layers() {
            if component_of(e) != COMP_ROSA_SULORA {
                total += self.cfg.heads * dh * dh * 4;
            }
            total += self.cfg.conv_width * self.cfg.hidden * 4; // LIV history
            total += 8 * 2; // ROSA sign-mask history
        }
        if self.jepa_enabled() {
            total += self.cfg.hidden * 4 + 8;
        }
        if self.ttt_e2e_enabled() {
            total += self.cfg.hidden * self.cfg.hidden * 4 + 8;
        }
        // Tier 2 Titans associative residual and test-time momentum.
        total += self.cfg.hidden * 2 * 4 + 2 * 4 + 8;
        total
    }
    pub fn chimera_schedule(&self) -> Vec<String> {
        (0..self.effective_layers())
            .map(|e| format!("LIV+{}", component_name(component_of(e))))
            .collect()
    }

    /// Hypernetwork conditioner: role latent -> per-layer (gate bias offset,
    /// candidate scale). Small latent in, scalars out; never matrices.
    pub fn effective_layers(&self) -> usize {
        self.cfg.layers * self.cfg.loops.max(1)
    }
    fn conditioning(&self, role: usize) -> Vec<(f32, f32)> {
        let cfg = &self.cfg;
        let latent = &self.params[self.role_off + role * cfg.role_dim..][..cfg.role_dim];
        let outs = 2 * cfg.layers;
        let w = &self.params[self.hyper_off..][..cfg.role_dim * outs];
        let b = &self.params[self.hyper_off + cfg.role_dim * outs..][..outs];
        let raw: Vec<f32> = (0..outs)
            .map(|o| {
                b[o] + (0..cfg.role_dim)
                    .map(|d| latent[d] * w[d * outs + o])
                    .sum::<f32>()
            })
            .collect();
        (0..self.effective_layers())
            .map(|e| {
                let l = e % cfg.layers;
                let iter = e / cfg.layers;
                let gate = raw[2 * l] + self.params[self.iter_off + iter * outs + 2 * l];
                let scale_raw =
                    raw[2 * l + 1] + self.params[self.iter_off + iter * outs + 2 * l + 1];
                (gate, 1.0 + 0.5 * scale_raw.tanh())
            })
            .collect()
    }

    /// Alpha-hypernetwork: role latent -> per-projection/per-basis FiLM
    /// (gamma, beta) over alpha coefficients:
    ///   alpha_eff[spec,row,k] = gamma[spec,k]*alpha[row,k]
    ///                           + beta[spec,k]*alpha_scale(spec)
    /// Same seed basis for every role; only the mixture changes. This is
    /// FiLM conditioning (Perez et al.) applied to PRANC coefficients
    /// instead of activations. Zero-init W2/b2 => gamma=1,beta=0 identity.
    /// Returns empty vec when disabled. Public for GUI/reporting.
    pub fn alpha_gates(&self, role: usize) -> Vec<(f32, f32)> {
        let cfg = &self.cfg;
        let r = cfg.alpha_hyper_rank;
        if r == 0 || cfg.dense {
            return Vec::new();
        }
        let outs = 2 * ALPHA_SPECS * cfg.basis_k;
        let base = self.alpha_hyper_off;
        let latent = &self.params[self.role_off + role * cfg.role_dim..][..cfg.role_dim];
        let mut hid = vec![0.0f32; r];
        for j in 0..r {
            let mut acc = self.params[base + cfg.role_dim * r + j];
            for d in 0..cfg.role_dim {
                acc += latent[d] * self.params[base + d * r + j];
            }
            hid[j] = acc.tanh();
        }
        let w2 = base + cfg.role_dim * r + r;
        let b2 = w2 + r * outs;
        let mut gates = Vec::with_capacity(ALPHA_SPECS * cfg.basis_k);
        for i in 0..ALPHA_SPECS * cfg.basis_k {
            let mut g = self.params[b2 + 2 * i];
            let mut b = self.params[b2 + 2 * i + 1];
            for j in 0..r {
                g += hid[j] * self.params[w2 + j * outs + 2 * i];
                b += hid[j] * self.params[w2 + j * outs + 2 * i + 1];
            }
            gates.push((1.0 + g.tanh(), b.tanh()));
        }
        gates
    }
    /// Learned bytes spent on alpha-hypernetwork generator.
    pub fn alpha_hyper_bytes(&self) -> usize {
        alpha_hyper_param_count(&self.cfg) * 4
    }
    fn alpha_scale(spec: &MatSpec) -> f32 {
        spec.gain / (spec.cols as f32).sqrt() * 1.41
    }

    fn embed(&self, token: usize, out: &mut [f32]) {
        let cfg = &self.cfg;
        let code = &self.params[self.emb_off + token * cfg.emb_dim..][..cfg.emb_dim];
        for v in out.iter_mut() {
            *v = 0.0;
        }
        for m in 0..cfg.emb_dim {
            let mut c = 0;
            while c < cfg.hidden {
                let packed = basis_block(cfg.seed ^ 0xe1b, m, 0, c / 32);
                let end = (c + 32).min(cfg.hidden);
                while c < end {
                    out[c] += code[m] * trit_from_bits(packed >> ((c % 32) * 2));
                    c += 1;
                }
            }
        }
        for c in 0..cfg.hidden {
            out[c] *= self.params[self.emb_scale_off + c];
        }
    }

    /// Inference matvec: basis generated row-by-row and discarded.
    /// No whole-matrix materialization anywhere in this path.
    fn matvec_infer(
        &self,
        spec_idx: usize,
        spec: &MatSpec,
        gates: &[(f32, f32)],
        x: &[f32],
        out: &mut [f32],
    ) {
        let cfg = &self.cfg;
        if cfg.dense {
            let dense_weights = spec.rows.checked_mul(spec.cols).and_then(|len| {
                spec.w_off
                    .checked_add(len)
                    .and_then(|end| self.params.get(spec.w_off..end))
            });
            let dense_bias = spec
                .b_off
                .checked_add(spec.rows)
                .and_then(|end| self.params.get(spec.b_off..end));
            if let (Some(weights), Some(bias)) = (dense_weights, dense_bias) {
                if let Ok(result) =
                    crate::gpu::try_dense_forward_cached(spec.rows, spec.cols, weights, bias, x)
                {
                    if result.len() == out.len() {
                        out.copy_from_slice(&result);
                        return;
                    }
                }
            }
            for r in 0..spec.rows {
                let row = &self.params[spec.w_off + r * spec.cols..][..spec.cols];
                out[r] = self.params[spec.b_off + r]
                    + row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
            }
            return;
        }
        let param_slice = |offset: usize, len: usize| {
            offset
                .checked_add(len)
                .and_then(|end| self.params.get(offset..end))
        };
        let gates_for_spec = spec_idx
            .checked_mul(cfg.basis_k)
            .and_then(|start| start.checked_add(cfg.basis_k).map(|end| (start, end)))
            .and_then(|(start, end)| gates.get(start..end));
        let projection = spec
            .rows
            .checked_mul(cfg.basis_k)
            .and_then(|alpha_len| {
                spec.rows.checked_mul(cfg.rank).and_then(|u_len| {
                    spec.cols
                        .checked_mul(cfg.rank)
                        .map(|v_len| (alpha_len, u_len, v_len))
                })
            })
            .and_then(|(alpha_len, u_len, v_len)| {
                Some(crate::gpu::Proj {
                    rows: spec.rows,
                    cols: spec.cols,
                    basis_k: cfg.basis_k,
                    rank: cfg.rank,
                    seed: spec.seed,
                    alpha: param_slice(spec.w_off, alpha_len)?,
                    u: param_slice(spec.u_off, u_len)?,
                    v: param_slice(spec.v_off, v_len)?,
                    bias: param_slice(spec.b_off, spec.rows)?,
                    gates: if gates.is_empty() {
                        None
                    } else {
                        gates_for_spec
                    },
                    alpha_scale: Self::alpha_scale(spec),
                })
            });
        if let Some(projection) = projection {
            if let Ok(result) = crate::gpu::try_project_forward_cached(&projection, x) {
                if result.len() == out.len() {
                    out.copy_from_slice(&result);
                    return;
                }
            }
        }
        // Low-rank part: vtx = V^T x once, then U_row . vtx per row.
        let mut vtx = [0.0f32; 64];
        for j in 0..cfg.rank {
            let mut acc = 0.0;
            for c in 0..spec.cols {
                acc += self.params[spec.v_off + c * cfg.rank + j] * x[c];
            }
            vtx[j] = acc;
        }
        for r in 0..spec.rows {
            let mut acc = self.params[spec.b_off + r];
            for j in 0..cfg.rank {
                acc += self.params[spec.u_off + r * cfg.rank + j] * vtx[j];
            }
            for k in 0..cfg.basis_k {
                let mut alpha = self.params[spec.w_off + r * cfg.basis_k + k];
                if !gates.is_empty() {
                    let (gamma, beta) = gates[spec_idx * cfg.basis_k + k];
                    alpha = gamma * alpha + beta * Self::alpha_scale(spec);
                }
                if alpha == 0.0 {
                    continue;
                }
                let mut dot = 0.0f32;
                let mut c = 0;
                while c < spec.cols {
                    let packed = basis_block(spec.seed, k, r, c / 32);
                    let end = (c + 32).min(spec.cols);
                    while c < end {
                        dot += trit_from_bits(packed >> ((c % 32) * 2)) * x[c];
                        c += 1;
                    }
                }
                acc += alpha * dot;
            }
            out[r] = acc;
        }
    }

    /// Combined dense W for training only (fast BPTT). Inference never calls this.
    fn materialize_train(&self, spec: &MatSpec) -> Vec<f32> {
        let cfg = &self.cfg;
        if cfg.dense {
            return self.params[spec.w_off..spec.w_off + spec.rows * spec.cols].to_vec();
        }
        let mut w = vec![0.0f32; spec.rows * spec.cols];
        for r in 0..spec.rows {
            for c in 0..spec.cols {
                let mut acc = 0.0;
                for k in 0..cfg.basis_k {
                    acc += self.params[spec.w_off + r * cfg.basis_k + k]
                        * basis_trit(spec.seed, k, r, c);
                }
                for j in 0..cfg.rank {
                    acc += self.params[spec.u_off + r * cfg.rank + j]
                        * self.params[spec.v_off + c * cfg.rank + j];
                }
                w[r * spec.cols + c] = acc;
            }
        }
        w
    }
    /// Precompute frozen ternary basis tiles for all specs (i8, k-major).
    /// Training materializes W every step; regenerating basis hashes per
    /// weight per step dominated step time at scale. Cache is train-only
    /// (~logical_weights * basis_k bytes); inference still generates
    /// row-by-row and discards.
    fn basis_cache(&self) -> Vec<Vec<i8>> {
        let cfg = &self.cfg;
        self.all_specs()
            .iter()
            .map(|spec| {
                if cfg.dense {
                    return Vec::new();
                }
                let mut out = vec![0i8; cfg.basis_k * spec.rows * spec.cols];
                for k in 0..cfg.basis_k {
                    for r in 0..spec.rows {
                        let mut c = 0;
                        while c < spec.cols {
                            let packed = basis_block(spec.seed, k, r, c / 32);
                            let end = (c + 32).min(spec.cols);
                            while c < end {
                                out[k * spec.rows * spec.cols + r * spec.cols + c] =
                                    trit_from_bits(packed >> ((c % 32) * 2)) as i8;
                                c += 1;
                            }
                        }
                    }
                }
                out
            })
            .collect()
    }
    fn materialize_cached(&self, spec: &MatSpec, basis: &[i8]) -> Vec<f32> {
        self.materialize_cached_gated(0, spec, basis, &[])
    }
    fn materialize_cached_gated(
        &self,
        spec_idx: usize,
        spec: &MatSpec,
        basis: &[i8],
        gates: &[(f32, f32)],
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        if cfg.dense || basis.is_empty() {
            return self.materialize_train(spec);
        }
        let mut w = vec![0.0f32; spec.rows * spec.cols];
        for r in 0..spec.rows {
            for c in 0..spec.cols {
                let mut acc = 0.0;
                for k in 0..cfg.basis_k {
                    let mut alpha = self.params[spec.w_off + r * cfg.basis_k + k];
                    if !gates.is_empty() {
                        let (gamma, beta) = gates[spec_idx * cfg.basis_k + k];
                        alpha = gamma * alpha + beta * Self::alpha_scale(spec);
                    }
                    acc += alpha * basis[k * spec.rows * spec.cols + r * spec.cols + c] as f32;
                }
                for j in 0..cfg.rank {
                    acc += self.params[spec.u_off + r * cfg.rank + j]
                        * self.params[spec.v_off + c * cfg.rank + j];
                }
                w[r * spec.cols + c] = acc;
            }
        }
        w
    }
    /// Materialize training matrices: legacy = one set; alpha-hyper =
    /// role-major flattened sets (roles x specs), computed once per step
    /// by callers and shared across batch chunks.
    fn materialize_role_mats(&self, basis: &[Vec<i8>]) -> Vec<Vec<f32>> {
        let specs = self.all_specs();
        if self.cfg.alpha_hyper_rank == 0 || self.cfg.dense {
            return specs
                .iter()
                .enumerate()
                .map(|(i, sp)| self.materialize_cached(sp, &basis[i]))
                .collect();
        }
        let mut out = Vec::with_capacity(self.cfg.roles.max(1) * specs.len());
        for r in 0..self.cfg.roles.max(1) {
            let gates = self.alpha_gates(r);
            for (i, sp) in specs.iter().enumerate() {
                out.push(self.materialize_cached_gated(i, sp, &basis[i], &gates));
            }
        }
        out
    }
    /// Names/shapes of procedural projections (for seedify fit / middle path).
    pub fn projection_shapes(&self) -> Vec<(String, usize, usize)> {
        let names = [
            "sm.q",
            "sm.k",
            "sm.v",
            "sm.gate",
            "ttt.q",
            "ttt.k",
            "ttt.v",
            "ttt.gate",
            "gdn.q",
            "gdn.k",
            "gdn.v",
            "gdn.gate",
            "sulora.router",
            "head",
        ];
        self.all_specs()
            .iter()
            .zip(names.iter())
            .map(|(s, n)| (n.to_string(), s.rows, s.cols))
            .collect()
    }
    pub fn projection_matrix(&self, name: &str) -> Option<Vec<f32>> {
        let idx = self
            .projection_shapes()
            .iter()
            .position(|(n, _, _)| n == name)?;
        Some(self.materialize_train(&self.all_specs()[idx]))
    }
    /// Middle path: fit alpha/U/V directly to a target matrix (alternating
    /// least squares per projection). Returns (mse_before, mse_after).
    pub fn fit_projection(
        &mut self,
        name: &str,
        target: &[f32],
        iters: usize,
    ) -> Result<(f64, f64), String> {
        if self.cfg.dense {
            return Err("fit_projection requires procedural model".into());
        }
        let shapes = self.projection_shapes();
        let idx = shapes
            .iter()
            .position(|(n, _, _)| n == name)
            .ok_or_else(|| format!("unknown projection {name}"))?;
        let spec = self.all_specs()[idx].clone();
        if target.len() != spec.rows * spec.cols {
            return Err(format!(
                "{name}: target {} values, need {}x{}",
                target.len(),
                spec.rows,
                spec.cols
            ));
        }
        let (rows, cols, k_basis, rank) = (spec.rows, spec.cols, self.cfg.basis_k, self.cfg.rank);
        let mse = |m: &KeimModel| -> f64 {
            let w = m.materialize_train(&spec);
            w.iter()
                .zip(target.iter())
                .map(|(a, b)| (*a - *b) as f64 * (*a - *b) as f64)
                .sum::<f64>()
                / target.len() as f64
        };
        let before = mse(self);
        // Basis matrices per k: B_k[r][c]
        let basis: Vec<Vec<f32>> = (0..k_basis)
            .map(|k| {
                (0..rows * cols)
                    .map(|i| basis_trit(spec.seed, k, i / cols, i % cols))
                    .collect()
            })
            .collect();
        for _ in 0..iters.max(1) {
            // alpha per row: LS on residual target - U V^T
            let u: Vec<f32> = self.params[spec.u_off..spec.u_off + rows * rank].to_vec();
            let v: Vec<f32> = self.params[spec.v_off..spec.v_off + cols * rank].to_vec();
            for r in 0..rows {
                let mut ata = vec![vec![0.0f64; k_basis]; k_basis];
                let mut atw = vec![0.0f64; k_basis];
                for c in 0..cols {
                    let mut resid = target[r * cols + c];
                    for j in 0..rank {
                        resid -= u[r * rank + j] * v[c * rank + j];
                    }
                    for a in 0..k_basis {
                        atw[a] += basis[a][r * cols + c] as f64 * resid as f64;
                        for b in 0..k_basis {
                            ata[a][b] +=
                                basis[a][r * cols + c] as f64 * basis[b][r * cols + c] as f64;
                        }
                    }
                }
                for a in 0..k_basis {
                    ata[a][a] += 1e-6;
                }
                let sol = solve_linear(ata, atw);
                for a in 0..k_basis {
                    self.params[spec.w_off + r * k_basis + a] = sol[a] as f32;
                }
            }
            // U per row: LS on residual target - alpha basis, regressors V
            let w_alpha = self.materialize_train(&spec); // includes old UV; subtract below via alpha-only recompute
            let mut alpha_mat = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let mut acc = 0.0;
                    for k in 0..k_basis {
                        acc += self.params[spec.w_off + r * k_basis + k] * basis[k][r * cols + c];
                    }
                    alpha_mat[r * cols + c] = acc;
                }
            }
            let _ = w_alpha;
            for r in 0..rows {
                let mut ata = vec![vec![0.0f64; rank]; rank];
                let mut atw = vec![0.0f64; rank];
                for c in 0..cols {
                    let resid = target[r * cols + c] - alpha_mat[r * cols + c];
                    for a in 0..rank {
                        atw[a] += v[c * rank + a] as f64 * resid as f64;
                        for b in 0..rank {
                            ata[a][b] += v[c * rank + a] as f64 * v[c * rank + b] as f64;
                        }
                    }
                }
                for a in 0..rank {
                    ata[a][a] += 1e-6;
                }
                let sol = solve_linear(ata, atw);
                for a in 0..rank {
                    self.params[spec.u_off + r * rank + a] = sol[a] as f32;
                }
            }
            // V per col: regressors U
            let u2: Vec<f32> = self.params[spec.u_off..spec.u_off + rows * rank].to_vec();
            for c in 0..cols {
                let mut ata = vec![vec![0.0f64; rank]; rank];
                let mut atw = vec![0.0f64; rank];
                for r in 0..rows {
                    let resid = target[r * cols + c] - alpha_mat[r * cols + c];
                    for a in 0..rank {
                        atw[a] += u2[r * rank + a] as f64 * resid as f64;
                        for b in 0..rank {
                            ata[a][b] += u2[r * rank + a] as f64 * u2[r * rank + b] as f64;
                        }
                    }
                }
                for a in 0..rank {
                    ata[a][a] += 1e-6;
                }
                let sol = solve_linear(ata, atw);
                for a in 0..rank {
                    self.params[spec.v_off + c * rank + a] = sol[a] as f32;
                }
            }
        }
        Ok((before, mse(self)))
    }
}

// ------------------------------------------------------------ inference state
/// Clone = snapshot/rollback for speculative decoding (src/speculative.rs):
/// a recurrent state cannot un-consume rejected draft tokens, so the
/// round-start state is snapshotted and replayed over accepted tokens.
#[derive(Clone)]
struct TitansRuntimeState {
    memory: Vec<f32>,
    momentum: Vec<f32>,
    surprise_ema: f32,
    surprise_threshold: f32,
    steps: u64,
}

impl TitansRuntimeState {
    fn new(hidden: usize) -> Self {
        Self {
            memory: vec![0.0; hidden],
            momentum: vec![0.0; hidden],
            surprise_ema: 0.0,
            surprise_threshold: TITANS_SURPRISE_THRESHOLD_DEFAULT,
            steps: 0,
        }
    }
}

#[derive(Clone)]
pub struct KeimState {
    /// Head-split matrix fast-state per effective layer (empty for ROSA layer).
    mat: Vec<Vec<f32>>,
    conv_hist: Vec<Vec<Vec<f32>>>,
    rosa_hist: Vec<Vec<u16>>, // sign masks of recent inputs (first 16 channels)
    cond: Vec<(f32, f32)>,
    alpha_gates: Vec<(f32, f32)>,
    /// Previous causal JEPA latent state; empty for legacy checkpoints.
    jepa_state: Vec<f32>,
    /// Counts actual JEPA predictor evaluations in this persisted session.
    jepa_steps: u64,
    /// TTT-E2E fast-weight matrix carried across the shared serving session.
    ttt_state: Vec<f32>,
    /// Counts actual TTT-E2E recurrence evaluations in this session.
    ttt_steps: u64,
    /// Bounded Tier 2 Titans MAL runtime state; Tier 1 retains its separate
    /// dense-memory implementation and does not consume PRNG-seeded weights.
    titans: TitansRuntimeState,
}

impl KeimState {
    /// Number of causal JEPA predictor evaluations performed in this state.
    pub fn jepa_steps(&self) -> u64 {
        self.jepa_steps
    }

    pub fn ttt_e2e_steps(&self) -> u64 {
        self.ttt_steps
    }

    pub fn titans_mal_steps(&self) -> u64 {
        self.titans.steps
    }

    /// Set the surprise floor for Titans test-time writes. Values are clamped
    /// to a finite, useful interval so callers cannot destabilize session state.
    pub fn set_titans_surprise_threshold(&mut self, threshold: f32) {
        if threshold.is_finite() {
            self.titans.surprise_threshold = threshold.clamp(1.0e-5, 4.0);
        }
    }

    /// Serialize the full Chimera recurrence (matrix fast-state, LIV conv
    /// history, ROSA masks, conditioning, alpha gates, JEPA/TTT state, and
    /// Titans runtime residual) so sessions can persist/transfer under one
    /// API model id (docs/session-state.md).
    /// Format KEIMST4: KEIMST3 fields plus bounded Titans MAL state and
    /// step counter. KEIMST1-3 remain readable; newly enabled state initializes
    /// its Titans residual and momentum to zero.
    pub fn to_bytes(&self, model: &KeimModel) -> Vec<u8> {
        let cfg = &model.cfg;
        let mut out = Vec::new();
        out.extend_from_slice(b"KEIMST4\0");
        for v in [
            cfg.seed,
            cfg.hidden as u64,
            cfg.layers as u64,
            cfg.loops as u64,
            cfg.heads as u64,
            cfg.conv_width as u64,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.mat.len() as u32).to_le_bytes());
        for m in &self.mat {
            put_f32s(&mut out, m);
        }
        out.extend_from_slice(&(self.conv_hist.len() as u32).to_le_bytes());
        for hist in &self.conv_hist {
            out.extend_from_slice(&(hist.len() as u32).to_le_bytes());
            for row in hist {
                put_f32s(&mut out, row);
            }
        }
        out.extend_from_slice(&(self.rosa_hist.len() as u32).to_le_bytes());
        for hist in &self.rosa_hist {
            out.extend_from_slice(&(hist.len() as u32).to_le_bytes());
            for x in hist {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        let cond: Vec<f32> = self.cond.iter().flat_map(|&(a, b)| [a, b]).collect();
        put_f32s(&mut out, &cond);
        let gates: Vec<f32> = self.alpha_gates.iter().flat_map(|&(a, b)| [a, b]).collect();
        put_f32s(&mut out, &gates);
        put_f32s(&mut out, &self.jepa_state);
        out.extend_from_slice(&self.jepa_steps.to_le_bytes());
        put_f32s(&mut out, &self.ttt_state);
        out.extend_from_slice(&self.ttt_steps.to_le_bytes());
        put_f32s(&mut out, &self.titans.memory);
        put_f32s(&mut out, &self.titans.momentum);
        out.extend_from_slice(&self.titans.surprise_ema.to_le_bytes());
        out.extend_from_slice(&self.titans.surprise_threshold.to_le_bytes());
        out.extend_from_slice(&self.titans.steps.to_le_bytes());
        out
    }

    /// Restore a serialized Chimera state; refuses cfg mismatch,
    /// truncation, trailing bytes, and non-finite values (fail closed:
    /// a corrupt session restarts fresh, never half-applies).
    pub fn from_bytes(model: &KeimModel, buf: &[u8]) -> Result<KeimState, String> {
        struct Rd<'a> {
            buf: &'a [u8],
            pos: usize,
        }
        impl Rd<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                let end = self
                    .pos
                    .checked_add(n)
                    .filter(|&e| e <= self.buf.len())
                    .ok_or("keimstate truncated")?;
                let s = &self.buf[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            fn u64(&mut self) -> Result<u64, String> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            fn u32(&mut self) -> Result<u32, String> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            fn f32s(&mut self, cap: usize) -> Result<Vec<f32>, String> {
                let n = self.u32()? as usize;
                if n > cap {
                    return Err(format!("keimstate vec {n} over cap {cap}"));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    let x = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
                    if !x.is_finite() {
                        return Err("keimstate non-finite value".into());
                    }
                    v.push(x);
                }
                Ok(v)
            }
        }
        let cfg = &model.cfg;
        let mut rd = Rd { buf, pos: 0 };
        let magic = rd.take(8)?;
        let format_version = match magic {
            b"KEIMST1\0" => 1,
            b"KEIMST2\0" => 2,
            b"KEIMST3\0" => 3,
            b"KEIMST4\0" => 4,
            _ => return Err("keimstate bad magic".into()),
        };
        let fp = [
            cfg.seed,
            cfg.hidden as u64,
            cfg.layers as u64,
            cfg.loops as u64,
            cfg.heads as u64,
            cfg.conv_width as u64,
        ];
        for want in fp {
            if rd.u64()? != want {
                return Err("keimstate cfg mismatch".into());
            }
        }
        let eff = model.effective_layers();
        let dh = model.d_head();
        let mat_cap = cfg.heads * dh * dh;
        if rd.u32()? as usize != eff {
            return Err("keimstate layer count mismatch".into());
        }
        let mut mat = Vec::with_capacity(eff);
        for e in 0..eff {
            let m = rd.f32s(mat_cap)?;
            let want = if component_of(e) == COMP_ROSA_SULORA {
                0
            } else {
                mat_cap
            };
            if m.len() != want {
                return Err("keimstate matrix shape mismatch".into());
            }
            mat.push(m);
        }
        if rd.u32()? as usize != eff {
            return Err("keimstate conv layer mismatch".into());
        }
        let mut conv_hist = Vec::with_capacity(eff);
        for _ in 0..eff {
            let rows = rd.u32()? as usize;
            if rows > cfg.conv_width.max(64) {
                return Err("keimstate conv history over cap".into());
            }
            let mut hist = Vec::with_capacity(rows);
            for _ in 0..rows {
                let row = rd.f32s(cfg.hidden)?;
                if row.len() != cfg.hidden {
                    return Err("keimstate conv row shape mismatch".into());
                }
                hist.push(row);
            }
            conv_hist.push(hist);
        }
        if rd.u32()? as usize != eff {
            return Err("keimstate rosa layer mismatch".into());
        }
        let mut rosa_hist = Vec::with_capacity(eff);
        for _ in 0..eff {
            let n = rd.u32()? as usize;
            if n > 4096 {
                return Err("keimstate rosa history over cap".into());
            }
            let mut hist = Vec::with_capacity(n);
            for _ in 0..n {
                hist.push(u16::from_le_bytes(rd.take(2)?.try_into().unwrap()));
            }
            rosa_hist.push(hist);
        }
        let pairs = |v: Vec<f32>| -> Result<Vec<(f32, f32)>, String> {
            if v.len() % 2 != 0 {
                return Err("keimstate odd pair vec".into());
            }
            Ok(v.chunks_exact(2).map(|c| (c[0], c[1])).collect())
        };
        let cond = pairs(rd.f32s(2 * eff)?)?;
        if cond.len() != eff {
            return Err("keimstate cond shape mismatch".into());
        }
        let alpha_gates = pairs(rd.f32s(2 * ALPHA_SPECS * cfg.basis_k.max(1))?)?;
        let (jepa_state, jepa_steps) = if format_version >= 2 {
            let state = rd.f32s(cfg.hidden)?;
            let expected = if model.jepa_enabled() { cfg.hidden } else { 0 };
            if state.len() != expected {
                return Err("keimstate JEPA state shape mismatch".into());
            }
            let steps = rd.u64()?;
            (state, steps)
        } else if model.jepa_enabled() {
            (vec![0.0; cfg.hidden], 0)
        } else {
            (Vec::new(), 0)
        };
        let (ttt_state, ttt_steps) = if format_version >= 3 {
            let state = rd.f32s(cfg.hidden * cfg.hidden)?;
            let expected = if model.ttt_e2e_enabled() {
                cfg.hidden * cfg.hidden
            } else {
                0
            };
            if state.len() != expected {
                return Err("keimstate TTT-E2E state shape mismatch".into());
            }
            (state, rd.u64()?)
        } else if let Some(mixer) = model.ttt_hidden_state.as_ref() {
            (mixer.initial_state.clone(), 0)
        } else {
            (Vec::new(), 0)
        };
        let titans = if format_version >= 4 {
            let memory = rd.f32s(cfg.hidden)?;
            let momentum = rd.f32s(cfg.hidden)?;
            if memory.len() != cfg.hidden || momentum.len() != cfg.hidden {
                return Err("keimstate Titans MAL state shape mismatch".into());
            }
            let surprise_ema = f32::from_le_bytes(rd.take(4)?.try_into().unwrap());
            let surprise_threshold = f32::from_le_bytes(rd.take(4)?.try_into().unwrap());
            if !surprise_ema.is_finite()
                || surprise_ema < 0.0
                || !surprise_threshold.is_finite()
                || !(1.0e-5..=4.0).contains(&surprise_threshold)
            {
                return Err("keimstate invalid Titans MAL gate".into());
            }
            TitansRuntimeState {
                memory,
                momentum,
                surprise_ema,
                surprise_threshold,
                steps: rd.u64()?,
            }
        } else {
            TitansRuntimeState::new(cfg.hidden)
        };
        if rd.pos != buf.len() {
            return Err("keimstate trailing bytes".into());
        }
        Ok(KeimState {
            mat,
            conv_hist,
            rosa_hist,
            cond,
            alpha_gates,
            jepa_state,
            jepa_steps,
            ttt_state,
            ttt_steps,
            titans,
        })
    }
}

struct CompCache {
    x_in: Vec<f32>,
    inp: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: [f32; 2],
    s_prev: Vec<f32>,
    patterns: [usize; ROSA_CHANNELS],
    sulora_z: Vec<f32>,
    router_w: Vec<f32>,
    out: Vec<f32>,
}

impl KeimModel {
    fn initial_state(&self, comp: usize) -> Vec<f32> {
        // Seed-initialized fast-weight matrix (TTT/SM/GDN), reset per sequence.
        let dh = self.d_head();
        let mut s = vec![0.0; self.cfg.heads * dh * dh];
        for head in 0..self.cfg.heads {
            for i in 0..dh {
                for j in 0..dh {
                    s[(head * dh + i) * dh + j] = 0.1 / (dh as f32).sqrt()
                        * basis_trit(self.cfg.seed ^ 0x5000 ^ comp as u64, head, i, j);
                }
            }
        }
        s
    }
    pub fn new_state(&self, role: usize) -> KeimState {
        KeimState {
            mat: (0..self.effective_layers())
                .map(|e| {
                    let comp = component_of(e);
                    if comp == COMP_ROSA_SULORA {
                        Vec::new()
                    } else {
                        self.initial_state(comp)
                    }
                })
                .collect(),
            conv_hist: vec![Vec::new(); self.effective_layers()],
            rosa_hist: vec![Vec::new(); self.effective_layers()],
            cond: self.conditioning(role),
            alpha_gates: self.alpha_gates(role),
            jepa_state: if self.jepa_enabled() {
                vec![0.0; self.cfg.hidden]
            } else {
                Vec::new()
            },
            jepa_steps: 0,
            ttt_state: self
                .ttt_hidden_state
                .as_ref()
                .map(|mixer| mixer.initial_state.clone())
                .unwrap_or_default(),
            ttt_steps: 0,
            titans: TitansRuntimeState::new(self.cfg.hidden),
        }
    }

    /// Step text through an existing Chimera state without generating:
    /// pseudo-AI turns absorb into the same recurrence the generator
    /// later inherits (shared session state, docs/session-state.md).
    /// Returns tokens absorbed. No-op (0) without a tokenizer.
    pub fn absorb_text(&self, st: &mut KeimState, text: &str) -> usize {
        if self.common_input_encoder.is_some() {
            return self.absorb_common_text(st, text).unwrap_or(0);
        }
        let Some(tok) = self.tokenizer.as_ref() else {
            return 0;
        };
        // Direct legacy model users retain the pre-v6 native-token behavior;
        // app/API loaders migrate before serving, so this branch is only a
        // compatibility path for checkpoints not yet activated for v1 input.
        let ids = tok.encode(text);
        for &token in &ids {
            let mut embedding = vec![0.0; self.cfg.hidden];
            self.embed(token, &mut embedding);
            self.step_embedding_with_hidden_mode(st, &embedding, false);
        }
        ids.len()
    }

    /// One Chimera component forward. `matvec(spec_idx, x, out)` abstracts
    /// inference (seed-generated tiles) vs training (materialized combined).
    /// Returns (component output before residual scale, new matrix state, cache).
    fn comp_forward<F: FnMut(usize, &[f32], &mut [f32])>(
        &self,
        e: usize,
        x_in: &[f32],
        inp: &[f32],
        s_prev: &[f32],
        rosa_hist: &[u16],
        gate_off: f32,
        use_gpu_recurrence: bool,
        mut matvec: F,
    ) -> (Vec<f32>, Vec<f32>, CompCache) {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let dh = self.d_head();
        let comp = component_of(e);
        let mut cache = CompCache {
            x_in: x_in.to_vec(),
            inp: inp.to_vec(),
            q: vec![0.0; h],
            k: vec![0.0; h],
            v: vec![0.0; h],
            gate: [0.0; 2],
            s_prev: s_prev.to_vec(),
            patterns: [0; ROSA_CHANNELS],
            sulora_z: vec![0.0; SULORA_DIM],
            router_w: vec![0.0; SULORA_EXPERTS],
            out: vec![0.0; h],
        };
        let mut out = vec![0.0; h];
        if comp == COMP_ROSA_SULORA {
            // ROSA: 1-bit suffix routes. Pattern per channel = sign bits of
            // last 4 inputs (incl. current); route identity is discrete and
            // treated as locally constant in backward, embedding codes train.
            let mut masks: Vec<u16> = rosa_hist.to_vec();
            let mut cur = 0u16;
            for ch in 0..ROSA_CHANNELS.min(h) {
                if x_in[ch] >= 0.0 {
                    cur |= 1 << ch;
                }
            }
            masks.push(cur);
            for ch in 0..ROSA_CHANNELS {
                let mut pat = 0usize;
                for s_ in 0..4 {
                    let idx = masks.len() as i32 - 4 + s_ as i32;
                    let bit = if idx >= 0 {
                        (masks[idx as usize] >> ch) & 1
                    } else {
                        0
                    };
                    pat |= (bit as usize) << s_;
                }
                cache.patterns[ch] = pat;
                let code_base = self.rosa_off + (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM;
                for c in 0..h {
                    let mut acc = 0.0;
                    for m in 0..ROSA_CODE_DIM {
                        acc += self.params[code_base + m]
                            * basis_trit(
                                cfg.seed ^ 0x205a,
                                (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM + m,
                                0,
                                c,
                            );
                    }
                    out[c] += acc * 0.1;
                }
            }
            // SuLoRA: shared seeded basis, soft-routed expert subspace scales.
            for m in 0..SULORA_DIM {
                let mut acc = 0.0;
                for c in 0..h {
                    acc += basis_trit(cfg.seed ^ 0x501a, m, 0, c) * inp[c];
                }
                cache.sulora_z[m] = acc / (h as f32).sqrt();
            }
            let mut logits = vec![0.0; SULORA_EXPERTS];
            matvec(12, inp, &mut logits);
            // Inference uses the cached procedural GPU kernel when available.
            // Training passes `use_gpu_recurrence = false` so its caches and
            // backward path continue to use the CPU reference equation.
            if use_gpu_recurrence {
                let codes_end = self.rosa_off + ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM;
                let scales_end = self.sulora_off + SULORA_EXPERTS * SULORA_DIM;
                if let Ok(gpu_out) = crate::gpu::try_rosa_sulora_cached(
                    h,
                    cfg.seed,
                    x_in,
                    inp,
                    rosa_hist,
                    &self.params[self.rosa_off..codes_end],
                    &self.params[self.sulora_off..scales_end],
                    &logits,
                ) {
                    if gpu_out.len() == h {
                        cache.out = gpu_out.clone();
                        return (gpu_out, Vec::new(), cache);
                    }
                }
            }
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0.0;
            for i in 0..SULORA_EXPERTS {
                cache.router_w[i] = (logits[i] - max).exp();
                sum += cache.router_w[i];
            }
            for w in cache.router_w.iter_mut() {
                *w /= sum;
            }
            let mut y = vec![0.0; SULORA_DIM];
            for m in 0..SULORA_DIM {
                let s_m: f32 = (0..SULORA_EXPERTS)
                    .map(|ex| {
                        cache.router_w[ex] * self.params[self.sulora_off + ex * SULORA_DIM + m]
                    })
                    .sum();
                y[m] = s_m * cache.sulora_z[m];
            }
            for c in 0..h {
                let mut acc = 0.0;
                for m in 0..SULORA_DIM {
                    acc += basis_trit(cfg.seed ^ 0x501a, m, 0, c) * y[m];
                }
                out[c] += acc / (SULORA_DIM as f32).sqrt();
            }
            cache.out = out.clone();
            return (out, Vec::new(), cache);
        }
        // Matrix-state components: State Matrix / TTT-E2E Hidden / Gated DeltaNet.
        let base = comp * 4;
        matvec(base, inp, &mut cache.q);
        matvec(base + 1, inp, &mut cache.k);
        matvec(base + 2, inp, &mut cache.v);
        let mut gate = [0.0f32; 2];
        matvec(base + 3, inp, &mut gate);
        gate[0] += gate_off;
        cache.gate = gate;
        let decay = sigmoid(gate[0]);
        let write = sigmoid(gate[1]);
        let eta = 0.25 * sigmoid(self.params[self.eta_off]);
        if comp == COMP_STATE_MATRIX {
            let cpu_step = || {
                crate::gpu::cpu_state_matrix_step(
                    cfg.heads, dh, &cache.q, &cache.k, &cache.v, s_prev, decay, write,
                )
                .expect("State Matrix recurrence dimensions must match the model config")
            };
            let (matrix_out, s_new) = if use_gpu_recurrence {
                crate::gpu::state_matrix_step_gpu(
                    cfg.heads, dh, &cache.q, &cache.k, &cache.v, s_prev, decay, write,
                )
                .unwrap_or_else(|_| cpu_step())
            } else {
                cpu_step()
            };
            out.copy_from_slice(&matrix_out);
            cache.out = out.clone();
            return (out, s_new, cache);
        }
        #[cfg(all(feature = "gpu", not(target_os = "android")))]
        if comp == COMP_TTT && use_gpu_recurrence {
            if let Ok((ttt_out, ttt_state)) = crate::gpu::ttt_step_gpu(
                cfg.heads, dh, &cache.q, &cache.k, &cache.v, s_prev, decay, eta,
            ) {
                out.copy_from_slice(&ttt_out);
                cache.out = out.clone();
                return (out, ttt_state, cache);
            }
        }
        #[cfg(all(feature = "gpu", not(target_os = "android")))]
        if comp == COMP_GATED_DELTA && use_gpu_recurrence {
            if let Ok((gated_out, gated_state)) = crate::gpu::keimkern_gated_delta_step_gpu(
                cfg.heads, dh, &cache.q, &cache.k, &cache.v, s_prev, decay, write,
            ) {
                out.copy_from_slice(&gated_out);
                cache.out = out.clone();
                return (out, gated_state, cache);
            }
        }
        let mut s_new = s_prev.to_vec();
        let a = 1.0 / (dh as f32).sqrt();
        for head in 0..cfg.heads {
            let off = head * dh;
            let mut q: Vec<f32> = cache.q[off..off + dh].to_vec();
            let mut k: Vec<f32> = cache.k[off..off + dh].to_vec();
            let v: Vec<f32> = cache.v[off..off + dh].to_vec();
            if comp == COMP_GATED_DELTA {
                // Gated DeltaNet q/k normalization (per head).
                let qn = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                let kn = k.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in q.iter_mut() {
                    *x /= qn;
                }
                for x in k.iter_mut() {
                    *x /= kn;
                }
            }
            let s_off = head * dh * dh;
            // pred = S_prev k
            let mut pred = vec![0.0; dh];
            for i in 0..dh {
                let mut acc = 0.0;
                for j in 0..dh {
                    acc += s_prev[s_off + i * dh + j] * k[j];
                }
                pred[i] = acc;
            }
            let denom = k.iter().map(|x| x * x).sum::<f32>() + 1.0;
            for i in 0..dh {
                for j in 0..dh {
                    let update = match comp {
                        COMP_STATE_MATRIX => write * a * v[i] * k[j],
                        COMP_TTT => eta * (v[i] - pred[i]) * k[j] / denom,
                        _ => write * (v[i] - pred[i]) * k[j], // gated delta rule
                    };
                    s_new[s_off + i * dh + j] = decay * s_prev[s_off + i * dh + j] + update;
                }
            }
            for i in 0..dh {
                let mut acc = 0.0;
                for j in 0..dh {
                    acc += s_new[s_off + i * dh + j] * q[j];
                }
                out[off + i] = a * acc;
            }
        }
        cache.out = out.clone();
        (out, s_new, cache)
    }

    /// One BPE token in, next-token logits out. Constant-size state, no KV cache.
    pub fn step(&self, st: &mut KeimState, token: usize) -> Vec<f32> {
        let mut emb = vec![0.0; self.cfg.hidden];
        self.embed(token, &mut emb);
        self.step_embedding(st, &emb)
    }

    /// Return the learned input embedding used by `step` for one native token.
    /// This is exposed for cross-tokenizer embedding alignment; it does not
    /// modify or bypass the Chimera recurrence stack.
    pub fn token_embedding(&self, token: usize) -> Option<Vec<f32>> {
        if token >= self.cfg.vocab {
            return None;
        }
        let mut embedding = vec![0.0; self.cfg.hidden];
        self.embed(token, &mut embedding);
        Some(embedding)
    }

    /// Return one row of the active output head for a token and role. This is
    /// used as the alignment target for model-native typed-token readouts.
    pub fn output_embedding(&self, token: usize, role: usize) -> Option<Vec<f32>> {
        if token >= self.cfg.vocab {
            return None;
        }
        let spec = &self.head;
        let cfg = &self.cfg;
        let gates = self.alpha_gates(role);
        let spec_index = ALPHA_SPECS - 1;
        let mut row = vec![0.0; spec.cols];
        if cfg.dense {
            row.copy_from_slice(&self.params[spec.w_off + token * spec.cols..][..spec.cols]);
            return Some(row);
        }
        for column in 0..spec.cols {
            let mut value = 0.0;
            for basis in 0..cfg.basis_k {
                let mut alpha = self.params[spec.w_off + token * cfg.basis_k + basis];
                if !gates.is_empty() {
                    let (gamma, beta) = gates[spec_index * cfg.basis_k + basis];
                    alpha = gamma * alpha + beta * Self::alpha_scale(spec);
                }
                value += alpha * basis_trit(spec.seed, basis, token, column);
            }
            for rank in 0..cfg.rank {
                value += self.params[spec.u_off + token * cfg.rank + rank]
                    * self.params[spec.v_off + column * cfg.rank + rank];
            }
            row[column] = value;
        }
        Some(row)
    }

    /// Attention-free Titans-style associative memory layer. Its two-layer
    /// SwiGLU projections are regenerated from the Tier 2 model seed; only the
    /// bounded residual and momentum live in shared recurrent session state.
    /// This is a deterministic compact prototype, not a trained low-rank
    /// checkpoint residual or a canonical Titans implementation.
    fn titans_mal_step(&self, x: &mut [f32], state: &mut TitansRuntimeState) {
        if !self.titans_mal_enabled {
            return;
        }
        let h = self.cfg.hidden;
        if state.memory.len() != h || state.momentum.len() != h {
            state.memory = vec![0.0; h];
            state.momentum = vec![0.0; h];
            state.surprise_ema = 0.0;
        }
        let width = h.min(32).max(1);
        let input_scale = 1.0 / ((2 * h) as f32).sqrt();
        let mut gates = vec![0.0f32; width];
        let mut values = vec![0.0f32; width];
        for row in 0..width {
            for col in 0..h {
                let z = x[col] + state.memory[col];
                gates[row] += basis_trit(self.cfg.seed ^ 0x5449_5441_4e53_0101, 0, row, col)
                    * z * input_scale;
                values[row] += basis_trit(self.cfg.seed ^ 0x5449_5441_4e53_0202, 0, row, col)
                    * z * input_scale;
            }
            for col in 0..h {
                let z = x[col] - state.memory[col];
                gates[row] += basis_trit(self.cfg.seed ^ 0x5449_5441_4e53_0101, 0, row, h + col)
                    * z * input_scale;
                values[row] += basis_trit(self.cfg.seed ^ 0x5449_5441_4e53_0202, 0, row, h + col)
                    * z * input_scale;
            }
        }
        let mut hidden = vec![0.0f32; width];
        for i in 0..width {
            let silu = gates[i] / (1.0 + (-gates[i]).exp());
            hidden[i] = silu * values[i];
        }
        let output_scale = 0.05 / (width as f32).sqrt();
        for col in 0..h {
            let mut output = 0.0f32;
            for row in 0..width {
                output += basis_trit(self.cfg.seed ^ 0x5449_5441_4e53_0303, 0, col, row)
                    * hidden[row];
            }
            x[col] += output * output_scale;
        }

        // One-vector associative reconstruction objective: L = 1/2 ||M-x||².
        // Surprise gates the local update; eta and decay adapt monotonically
        // with normalized surprise and both state vectors remain bounded.
        let surprise = x
            .iter()
            .zip(&state.memory)
            .map(|(value, memory)| (value - memory).powi(2))
            .sum::<f32>()
            / h as f32;
        let old_ema = state.surprise_ema;
        state.surprise_ema = if old_ema == 0.0 {
            surprise
        } else {
            0.99 * old_ema + 0.01 * surprise
        };
        if surprise >= state.surprise_threshold {
            let relative = (surprise / (old_ema + 1.0e-4)).clamp(0.0, 8.0);
            let adapt = relative / (1.0 + relative);
            let eta = (TITANS_MOMENTUM_DECAY_BASE + 0.12 * adapt).clamp(0.5, 0.98);
            let alpha = (0.001 + 0.009 * adapt).clamp(0.001, 0.01);
            for i in 0..h {
                let grad = state.memory[i] - x[i];
                let momentum = (eta * state.momentum[i] - TITANS_WRITE_RATE * grad)
                    .clamp(-0.5, 0.5);
                state.momentum[i] = momentum;
                state.memory[i] = ((1.0 - alpha) * state.memory[i] + momentum)
                    .clamp(-4.0, 4.0);
            }
        }
        state.steps = state.steps.saturating_add(1);
    }

    /// One embedding vector in (text or encoder-free media projection,
    /// see core_multimodal), next-token logits out. Same Chimera path.
    pub fn step_embedding(&self, st: &mut KeimState, emb_in: &[f32]) -> Vec<f32> {
        self.step_embedding_with_hidden(st, emb_in).0
    }

    /// One aligned input embedding through the full Chimera stack, returning
    /// both its ordinary Keim logits and the final recurrent hidden state.
    pub fn step_embedding_with_hidden(
        &self,
        st: &mut KeimState,
        emb_in: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        self.step_embedding_with_hidden_mode(st, emb_in, true)
    }

    fn step_embedding_with_hidden_mode(
        &self,
        st: &mut KeimState,
        emb_in: &[f32],
        apply_titans: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        assert_eq!(emb_in.len(), h, "embedding width must equal hidden");
        let emb = emb_in.to_vec();
        let mut x = emb.clone();
        let eff = self.effective_layers();
        let specs = self.all_specs();
        for e in 0..eff {
            let l = e % cfg.layers;
            if e > 0 && l == 0 {
                for c in 0..h {
                    x[c] += emb[c];
                }
            }
            let x_in = x.clone();
            // LIV depthwise causal conv + learned input scales.
            let cpu_liv_step = || {
                let mut result = vec![0.0; h];
                for c in 0..h {
                    let mut acc = x[c] * self.params[self.norm_off + c];
                    for s_ in 0..cfg.conv_width {
                        let src = if s_ == 0 {
                            x[c]
                        } else if st.conv_hist[e].len() >= s_ {
                            st.conv_hist[e][st.conv_hist[e].len() - s_][c]
                        } else {
                            0.0
                        };
                        acc += self.params[self.conv_off + c * cfg.conv_width + s_] * src;
                    }
                    result[c] = acc;
                }
                result
            };
            #[cfg(all(feature = "gpu", not(target_os = "android")))]
            let inp = {
                let history: Vec<f32> = st.conv_hist[e]
                    .iter()
                    .flat_map(|row| row.iter().copied())
                    .collect();
                let weights = &self.params[self.conv_off..self.conv_off + h * cfg.conv_width];
                let input_scale = &self.params[self.norm_off..self.norm_off + h];
                crate::gpu::liv_token_step_gpu(
                    h,
                    cfg.conv_width,
                    &x,
                    &history,
                    st.conv_hist[e].len(),
                    weights,
                    input_scale,
                )
                .unwrap_or_else(|_| cpu_liv_step())
            };
            #[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
            let inp = cpu_liv_step();
            st.conv_hist[e].push(x.clone());
            if st.conv_hist[e].len() > cfg.conv_width {
                st.conv_hist[e].remove(0);
            }
            let (gate_off, cand_scale) = st.cond[e];
            let (out, s_new, _cache) = self.comp_forward(
                e,
                &x_in,
                &inp,
                &st.mat[e],
                &st.rosa_hist[e],
                gate_off,
                true,
                |idx, inp_, out_| self.matvec_infer(idx, &specs[idx], &st.alpha_gates, inp_, out_),
            );
            if !s_new.is_empty() {
                st.mat[e] = s_new;
            }
            // ROSA sign history update.
            let mut mask = 0u16;
            for ch in 0..ROSA_CHANNELS.min(h) {
                if x_in[ch] >= 0.0 {
                    mask |= 1 << ch;
                }
            }
            st.rosa_hist[e].push(mask);
            if st.rosa_hist[e].len() > 8 {
                st.rosa_hist[e].remove(0);
            }
            let scale = self.params[self.comp_scale_off + component_of(e)] * cand_scale;
            let mut new_x = vec![0.0; h];
            for c in 0..h {
                new_x[c] = x_in[c] + scale * out[c];
            }
            if cfg.adaptive_halting && l + 1 == cfg.layers && e + 1 < eff {
                let delta = new_x
                    .iter()
                    .zip(x_in.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                x = new_x;
                if delta < cfg.halt_threshold {
                    break;
                }
                continue;
            }
            x = new_x;
        }
        if let Some(mixer) = self.ttt_hidden_state.as_ref() {
            if st.ttt_state.len() != h * h {
                st.ttt_state = mixer.initial_state.clone();
            }
            let ttt_output = mixer.step_in_place(&x, &mut st.ttt_state);
            for c in 0..h {
                x[c] += ttt_output[c];
            }
            st.ttt_steps = st.ttt_steps.saturating_add(1);
        }
        if apply_titans {
            self.titans_mal_step(&mut x, &mut st.titans);
        }
        if self.jepa_enabled() {
            if st.jepa_state.len() != h {
                st.jepa_state = vec![0.0; h];
            }
            let (predicted_state, _) = self
                .jepa_forward(&st.jepa_state, &x)
                .expect("enabled JEPA component has parameters");
            for c in 0..h {
                x[c] += predicted_state[c];
            }
            st.jepa_state = predicted_state;
            st.jepa_steps = st.jepa_steps.saturating_add(1);
        }
        let mut logits = vec![0.0; cfg.vocab];
        self.matvec_infer(
            ALPHA_SPECS - 1,
            &self.head,
            &st.alpha_gates,
            &x,
            &mut logits,
        );
        (logits, x)
    }
}
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn matvec_dense(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}
fn matvec_t_dense(w: &[f32], rows: usize, cols: usize, y: &[f32], out: &mut [f32]) {
    for c in 0..cols {
        out[c] = 0.0;
    }
    for r in 0..rows {
        if y[r] == 0.0 {
            continue;
        }
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c] += row[c] * y[r];
        }
    }
}

#[derive(Clone)]
pub struct Example {
    pub tokens: Vec<u32>,
    /// mask[i] = train/eval loss on predicting tokens[i] (i>=1)
    pub mask: Vec<bool>,
    pub role: usize,
    /// Optional common-input row per model step. When present, `tokens` and
    /// `mask` hold output targets aligned to byte-step positions.
    pub common_input_rows: Option<Vec<usize>>,
}

/// Build a bounded, ephemeral training example from one completed exchange.
/// Only final-answer tokens are supervised; user text is context, not a target.
fn online_turn_example(
    model: &KeimModel,
    query: &str,
    answer: &str,
    role: usize,
) -> Result<Example, String> {
    if role >= model.cfg.roles {
        return Err(format!("role {role} is outside the model role table"));
    }
    if answer.trim().is_empty() {
        return Err("completed answer is empty".into());
    }
    let encoder = model.common_input_encoder.as_ref().ok_or_else(|| {
        "online common-input training requires a migrated common byte/event encoder".to_string()
    })?;
    let tokenizer = model
        .tokenizer
        .as_ref()
        .ok_or_else(|| "online training requires a checkpoint tokenizer".to_string())?;
    let bounded_answer: String = answer.chars().take(2_048).collect();
    // Known scalars retain their checkpoint-native BPE IDs. Any unseen scalar
    // is represented by virtual UTF-8 byte targets scored from the persisted
    // common text-byte embeddings, so online supervision never uses <unk>.
    let mut answer_tokens = tokenizer.encode_lossless(&bounded_answer);
    if tokenizer.decode_lossless(&answer_tokens) != bounded_answer {
        return Err("lossless BPE byte-fallback codec failed to round-trip answer".into());
    }
    if answer_tokens.is_empty() {
        return Err("completed answer produced no tokenizer targets".into());
    }
    answer_tokens.truncate(ONLINE_TURN_MAX_ANSWER_TOKENS);
    let answer_pieces: Vec<Vec<u8>> = answer_tokens
        .iter()
        .map(|&token| tokenizer.decode_lossless_bytes(&[token]))
        .collect();
    let mut target_count = answer_tokens.len();
    let prefix_bytes = b"User: ".len() + b"\nAssistant: ".len();
    let prior_answer_bytes = |count: usize| {
        answer_pieces
            .iter()
            .take(count.saturating_sub(1))
            .map(Vec::len)
            .sum::<usize>()
    };
    while target_count > 1
        && prefix_bytes + prior_answer_bytes(target_count) > ONLINE_TURN_MAX_COMMON_INPUT_BYTES
    {
        target_count -= 1;
    }
    answer_tokens.truncate(target_count);
    let query_budget = ONLINE_TURN_MAX_COMMON_INPUT_BYTES
        .saturating_sub(prefix_bytes + prior_answer_bytes(target_count));
    let bounded_query: String = query
        .chars()
        .rev()
        .take(4_096)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let query_bytes = bounded_query.as_bytes();
    let query_suffix = &query_bytes[query_bytes.len().saturating_sub(query_budget)..];
    let mut input_bytes = b"User: ".to_vec();
    input_bytes.extend_from_slice(query_suffix);
    input_bytes.extend_from_slice(b"\nAssistant: ");
    let mut input_rows: Vec<usize> = input_bytes.iter().map(|byte| *byte as usize).collect();
    let mut targets = vec![0u32; input_rows.len() + 1];
    let mut mask = vec![false; input_rows.len() + 1];
    let mut target_position = input_rows.len();
    targets[target_position] = answer_tokens[0] as u32;
    mask[target_position] = true;
    for target_index in 0..answer_tokens.len().saturating_sub(1) {
        let piece = &answer_pieces[target_index];
        input_rows.extend(piece.iter().map(|byte| *byte as usize));
        target_position = input_rows.len();
        targets.resize(target_position + 1, 0);
        mask.resize(target_position + 1, false);
        targets[target_position] = answer_tokens[target_index + 1] as u32;
        mask[target_position] = true;
    }
    if input_rows.is_empty() || input_rows.len() > ONLINE_TURN_MAX_COMMON_INPUT_BYTES {
        return Err("online common-input example exceeded its byte bound".into());
    }
    if input_rows.iter().any(|&row| {
        row >= COMMON_INPUT_V1_ROWS || row * model.cfg.hidden >= encoder.embeddings.len()
    }) {
        return Err("online example contains a row outside the common input encoder".into());
    }
    Ok(Example {
        tokens: targets,
        mask,
        role,
        common_input_rows: Some(input_rows),
    })
}

/// Train the complete shared Chimera model once after an answer has been
/// selected. No draft or intermediate candidate is accepted by this API.
/// The example is held only in memory; only updated weights/counters are
/// later serialized by the caller's checkpoint path.
pub fn train_online_turn(
    model: &mut KeimModel,
    query: &str,
    answer: &str,
    role: usize,
) -> Result<TrainReport, String> {
    model.enable_common_input_v1(32, 0.03)?;
    model.enable_common_output_byte_fallback_v2()?;
    let example = online_turn_example(model, query, answer, role)?;
    let seed = model.cfg.seed
        ^ model.jepa_training_steps().rotate_left(17)
        ^ model.ttt_e2e_training_steps().rotate_left(31)
        ^ 0x4f4e_4c49_4e45_5455;
    let report = train(model, std::slice::from_ref(&example), 1, 1, 1.0e-4, seed, 0);
    if report.tokens == 0 || !report.final_loss.is_finite() {
        return Err("full-model online update produced no finite training loss".into());
    }
    let output_targets: Vec<u32> = example
        .tokens
        .iter()
        .zip(&example.mask)
        .filter_map(|(&target, &enabled)| enabled.then_some(target))
        .collect();
    model.record_common_output_fallback_targets(&output_targets);
    Ok(report)
}

/// Train a private candidate, publish a validated checkpoint atomically, and
/// only then replace the live model. A failed update or save leaves both the
/// in-memory model and the last published checkpoint unchanged.
pub fn train_online_turn_and_save(
    model: &mut KeimModel,
    query: &str,
    answer: &str,
    role: usize,
    checkpoint_path: &str,
) -> Result<(TrainReport, usize), String> {
    use std::path::Path;

    static ONLINE_CHECKPOINT_UPDATE_LOCK: Mutex<()> = Mutex::new(());
    static NEXT_ONLINE_STAGE: AtomicU64 = AtomicU64::new(0);
    let _update_guard = ONLINE_CHECKPOINT_UPDATE_LOCK
        .lock()
        .map_err(|_| "online checkpoint update lock is poisoned".to_string())?;
    let mut candidate = match load_checkpoint(checkpoint_path) {
        Ok(latest) => latest,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => model.clone(),
        Err(error) => {
            return Err(format!(
                "could not load the current checkpoint before online update: {error}"
            ));
        }
    };
    candidate
        .enable_common_input_v1(32, 0.03)
        .map_err(|error| format!("could not migrate common input before online save: {error}"))?;
    let report = train_online_turn(&mut candidate, query, answer, role)?;
    let destination = Path::new(checkpoint_path);
    let filename = destination
        .file_name()
        .ok_or_else(|| "checkpoint path has no filename".to_string())?;
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;

    let mut stage_path = None;
    for _ in 0..32 {
        let sequence = NEXT_ONLINE_STAGE.fetch_add(1, Ordering::Relaxed);
        let stage = parent.join(format!(
            ".{}.candidate-{}-{sequence}.tmp",
            filename.to_string_lossy(),
            std::process::id()
        ));
        if !stage.exists() {
            stage_path = Some(stage);
            break;
        }
    }
    let stage_path = stage_path.ok_or_else(|| {
        "could not allocate a temporary path for the online checkpoint".to_string()
    })?;
    let stage_string = stage_path.to_string_lossy().into_owned();
    let checkpoint_bytes = match save_checkpoint(&candidate, &stage_string) {
        Ok(bytes) => bytes,
        Err(error) => {
            let _ = std::fs::remove_file(&stage_path);
            return Err(format!("could not stage online checkpoint: {error}"));
        }
    };
    let staged_model = match load_checkpoint(&stage_string) {
        Ok(staged_model) => staged_model,
        Err(error) => {
            let _ = std::fs::remove_file(&stage_path);
            return Err(format!(
                "staged online checkpoint failed validation: {error}"
            ));
        }
    };
    if serialize_checkpoint(&staged_model) != serialize_checkpoint(&candidate) {
        let _ = std::fs::remove_file(&stage_path);
        return Err("staged online checkpoint did not round-trip exactly".into());
    }
    if let Err(error) = atomic_replace_checkpoint(&stage_path, destination) {
        let _ = std::fs::remove_file(&stage_path);
        return Err(format!("could not publish online checkpoint: {error}"));
    }
    #[cfg(unix)]
    if let Ok(directory) = std::fs::File::open(parent) {
        let _ = directory.sync_all();
    }
    *model = candidate;
    remove_process_online_stage_artifacts(parent, filename, std::process::id());
    prune_stale_online_stage_artifacts(parent, filename);
    Ok((report, checkpoint_bytes))
}

/// Remove only abandoned candidate files created by this online-update path.
/// A one-day age cutoff avoids touching a stage another process may still be
/// writing; normal failed updates remove their own stage immediately.
fn prune_stale_online_stage_artifacts(
    parent: &std::path::Path,
    checkpoint_filename: &std::ffi::OsStr,
) {
    prune_stale_online_stage_artifacts_older_than(
        parent,
        checkpoint_filename,
        std::time::Duration::from_secs(24 * 60 * 60),
    );
}

fn prune_stale_online_stage_artifacts_older_than(
    parent: &std::path::Path,
    checkpoint_filename: &std::ffi::OsStr,
    stale_after: std::time::Duration,
) {
    use std::time::SystemTime;

    let prefix = format!(".{}.candidate-", checkpoint_filename.to_string_lossy());
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with(&prefix) || !name.ends_with(".tmp") {
            continue;
        }
        if !entry.file_type().is_ok_and(|file_type| file_type.is_file()) {
            continue;
        }
        let Ok(modified) = entry.metadata().and_then(|metadata| metadata.modified()) else {
            continue;
        };
        if now
            .duration_since(modified)
            .is_ok_and(|age| age >= stale_after)
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Remove abandoned candidate checkpoints created by this process only.
/// Called after the replacement is durable and the update lock is held, so
/// another thread in this process cannot still be writing one of these files.
fn remove_process_online_stage_artifacts(
    parent: &std::path::Path,
    checkpoint_filename: &std::ffi::OsStr,
    process_id: u32,
) {
    let prefix = format!(
        ".{}.candidate-{process_id}-",
        checkpoint_filename.to_string_lossy()
    );
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(&prefix)
            && name.ends_with(".tmp")
            && entry.file_type().is_ok_and(|file_type| file_type.is_file())
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

struct StepCache {
    comps: Vec<CompCache>,
    jepa: Option<JepaStepCache>,
}

struct JepaStepCache {
    state: Vec<f32>,
    input: Vec<f32>,
    hidden: Vec<f32>,
}

fn jepa_backward(
    model: &KeimModel,
    cache: &JepaStepCache,
    d_output: &[f32],
    grad: &mut [f32],
    prefer_gpu: bool,
) -> (Vec<f32>, Vec<f32>, bool) {
    let (w1, b1, w2, b2, hid) = model
        .jepa_offsets()
        .expect("JEPA cache exists only for enabled predictor");
    let parameter_end = b2 + model.cfg.hidden;
    let backward = crate::gpu_active_jepa::active_jepa_backward_with_fallback(
        model.cfg.hidden,
        hid,
        &model.params[w1..b1],
        &model.params[b1..w2],
        &model.params[w2..b2],
        &model.params[b2..parameter_end],
        &cache.state,
        &cache.input,
        &cache.hidden,
        d_output,
        prefer_gpu,
    )
    .expect("validated active JEPA backward tensors");
    for (destination, contribution) in grad[w1..parameter_end]
        .iter_mut()
        .zip(backward.parameter_grads)
    {
        *destination += contribution;
    }
    (
        backward.d_input,
        backward.d_state,
        backward.used_webgpu_dispatch,
    )
}

fn conditioning_raw(model: &KeimModel, role: usize) -> Vec<f32> {
    let cfg = &model.cfg;
    let latent = &model.params[model.role_off + role * cfg.role_dim..][..cfg.role_dim];
    let outs = 2 * cfg.layers;
    let w = &model.params[model.hyper_off..][..cfg.role_dim * outs];
    let b = &model.params[model.hyper_off + cfg.role_dim * outs..][..outs];
    (0..outs)
        .map(|o| {
            b[o] + (0..cfg.role_dim)
                .map(|d| latent[d] * w[d * outs + o])
                .sum::<f32>()
        })
        .collect()
}

struct BatchGrad {
    loss: f64,
    tokens: usize,
    examples: usize,
    grad: Vec<f32>,
    common_input_grad: Option<Vec<f32>>,
    ttt_grad: Option<TttHiddenStateGradients>,
    #[cfg(test)]
    webgpu_head_gradient_used: bool,
    #[cfg(test)]
    webgpu_dense_backward_used: bool,
    #[cfg(test)]
    webgpu_active_jepa_used: bool,
    #[cfg(test)]
    webgpu_matrix_recurrence_used: bool,
    #[cfg(test)]
    webgpu_rosa_sulora_backward_used: bool,
}

/// Forward+backward over a slice of examples. Training materializes combined
/// matrices once per batch (shared, read-only); inference never does.
/// Matrix fast-state carry across tokens is stop-gradient (truncated):
/// gradients flow through each step's update/readout, not through S history.
pub type SoftTargets = Vec<(usize, Vec<(usize, f32)>)>;
fn batch_grad(
    model: &KeimModel,
    mats: &[Vec<f32>],
    basis: &[Vec<i8>],
    examples: &[Example],
    soft: Option<&[SoftTargets]>,
    kl_weight: f32,
    prefer_gpu_head_gradient: bool,
) -> BatchGrad {
    let cfg = &model.cfg;
    let h = cfg.hidden;
    let dh = model.d_head();
    let specs = model.all_specs();
    let mut grad = vec![0.0f32; model.params.len()];
    let mut common_input_grad = model
        .common_input_encoder
        .as_ref()
        .map(|encoder| vec![0.0f32; encoder.embeddings.len()]);
    // Alpha-hypernetwork: per-role materialized matrices + per-role dW,
    // converted back through gates after the example loop. Off = legacy.
    let alpha_on = cfg.alpha_hyper_rank > 0 && !cfg.dense;
    let nrole = if alpha_on { cfg.roles.max(1) } else { 1 };
    let gates_by_role: Vec<Vec<(f32, f32)>> = (0..nrole)
        .map(|r| {
            if alpha_on {
                model.alpha_gates(r)
            } else {
                Vec::new()
            }
        })
        .collect();
    let role_mats: Vec<Vec<Vec<f32>>> = if alpha_on {
        if mats.len() == nrole * specs.len() {
            // Caller pre-materialized role-major matrices once per step.
            (0..nrole)
                .map(|r| mats[r * specs.len()..(r + 1) * specs.len()].to_vec())
                .collect()
        } else {
            (0..nrole)
                .map(|r| {
                    specs
                        .iter()
                        .enumerate()
                        .map(|(i, sp)| {
                            model.materialize_cached_gated(i, sp, &basis[i], &gates_by_role[r])
                        })
                        .collect()
                })
                .collect()
        }
    } else {
        Vec::new()
    };
    let mat_of = |role_i: usize, idx: usize| -> &Vec<f32> {
        if alpha_on {
            &role_mats[role_i][idx]
        } else {
            &mats[idx]
        }
    };
    let mut dw_roles: Vec<Vec<Vec<f32>>> = (0..nrole)
        .map(|_| specs.iter().map(|s| vec![0.0; s.rows * s.cols]).collect())
        .collect();
    let mut ttt_grad_total: Option<TttHiddenStateGradients> = None;
    let mut loss = 0.0f64;
    let mut tokens = 0usize;
    let head_idx = specs.len() - 1;
    let eff = model.effective_layers();
    #[cfg(test)]
    let mut webgpu_head_gradient_used = false;
    #[cfg(test)]
    let mut webgpu_dense_backward_used = false;
    #[cfg(test)]
    let mut webgpu_active_jepa_used = false;
    #[cfg(test)]
    let mut webgpu_matrix_recurrence_used = false;
    #[cfg(test)]
    let mut webgpu_rosa_sulora_backward_used = false;

    for (ex_idx, ex) in examples.iter().enumerate() {
        let role_i = if alpha_on {
            ex.role % cfg.roles.max(1)
        } else {
            0
        };
        let t_len = ex.tokens.len().saturating_sub(1);
        if t_len == 0 {
            continue;
        }
        // Keep ordinary online examples bit-for-bit on the legacy BPE output
        // softmax. Add byte candidates only when this example needs fallback.
        let has_byte_fallback_targets = ex.tokens.iter().any(|&token| token as usize >= cfg.vocab);
        let output_vocab = cfg.vocab + if has_byte_fallback_targets { 256 } else { 0 };
        let raw = conditioning_raw(model, ex.role);
        let cond: Vec<(f32, f32)> = (0..eff)
            .map(|e| {
                let l = e % cfg.layers;
                let iter = e / cfg.layers;
                let outs = 2 * cfg.layers;
                (
                    raw[2 * l] + model.params[model.iter_off + iter * outs + 2 * l],
                    1.0 + 0.5
                        * (raw[2 * l + 1] + model.params[model.iter_off + iter * outs + 2 * l + 1])
                            .tanh(),
                )
            })
            .collect();
        // ---- forward
        let mut caches: Vec<StepCache> = Vec::with_capacity(t_len);
        let mut mat_state: Vec<Vec<f32>> = (0..eff)
            .map(|e| {
                let comp = component_of(e);
                if comp == COMP_ROSA_SULORA {
                    Vec::new()
                } else {
                    model.initial_state(comp)
                }
            })
            .collect();
        let mut rosa_hist: Vec<Vec<u16>> = vec![Vec::new(); eff];
        let mut jepa_state = if model.jepa_enabled() {
            vec![0.0; h]
        } else {
            Vec::new()
        };
        // Keep the stateful Titans forward aligned with token-by-token
        // inference. Its fixed seeded projection uses a straight-through
        // identity derivative; MAL weights are not trained by this routine.
        let mut titans_state = TitansRuntimeState::new(h);
        let mut logits_all: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        let mut x_final: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        let mut pre_ttt_x: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let mut emb = vec![0.0; h];
            if let Some(input_rows) = ex.common_input_rows.as_ref() {
                let row = input_rows[t];
                let encoder = model
                    .common_input_encoder
                    .as_ref()
                    .expect("common-input example requires a migrated encoder");
                let start = row * h;
                emb.copy_from_slice(&encoder.embeddings[start..start + h]);
            } else {
                model.embed(ex.tokens[t] as usize, &mut emb);
            }
            let mut x = emb.clone();
            let mut cache = StepCache {
                comps: Vec::new(),
                jepa: None,
            };
            for e in 0..eff {
                let l = e % cfg.layers;
                if e > 0 && l == 0 {
                    for c in 0..h {
                        x[c] += emb[c];
                    }
                }
                let x_in = x.clone();
                let mut inp = vec![0.0; h];
                for c in 0..h {
                    let mut acc = x[c] * model.params[model.norm_off + c];
                    for s_ in 0..cfg.conv_width {
                        let src = if s_ == 0 {
                            x[c]
                        } else if t >= s_ {
                            caches[t - s_].comps[e].x_in[c]
                        } else {
                            0.0
                        };
                        acc += model.params[model.conv_off + c * cfg.conv_width + s_] * src;
                    }
                    inp[c] = acc;
                }
                let (gate_off, cand_scale) = cond[e];
                let (out, s_new, comp_cache) = model.comp_forward(
                    e,
                    &x_in,
                    &inp,
                    &mat_state[e],
                    &rosa_hist[e],
                    gate_off,
                    false,
                    |idx, inp_, out_| {
                        matvec_dense(
                            mat_of(role_i, idx),
                            specs[idx].rows,
                            specs[idx].cols,
                            inp_,
                            out_,
                        );
                        for r in 0..specs[idx].rows {
                            out_[r] += model.params[specs[idx].b_off + r];
                        }
                    },
                );
                if !s_new.is_empty() {
                    mat_state[e] = s_new;
                }
                let mut mask = 0u16;
                for ch in 0..ROSA_CHANNELS.min(h) {
                    if x_in[ch] >= 0.0 {
                        mask |= 1 << ch;
                    }
                }
                rosa_hist[e].push(mask);
                if rosa_hist[e].len() > 8 {
                    rosa_hist[e].remove(0);
                }
                let scale = model.params[model.comp_scale_off + component_of(e)] * cand_scale;
                let mut new_x = vec![0.0; h];
                for c in 0..h {
                    new_x[c] = x_in[c] + scale * out[c];
                }
                cache.comps.push(comp_cache);
                x = new_x;
            }
            pre_ttt_x.push(x);
            caches.push(cache);
        }
        let (ttt_outputs, ttt_cache) = if let Some(mixer) = &model.ttt_hidden_state {
            let (outputs, cache) = mixer.forward(&pre_ttt_x);
            (outputs, Some(cache))
        } else {
            (vec![vec![0.0; h]; t_len], None)
        };
        for t in 0..t_len {
            let mut x = pre_ttt_x[t].clone();
            if model.ttt_hidden_state.is_some() {
                for c in 0..h {
                    x[c] += ttt_outputs[t][c];
                }
            }
            model.titans_mal_step(&mut x, &mut titans_state);
            if model.jepa_enabled() {
                let previous_state = jepa_state.clone();
                let input = x.clone();
                let (predicted_state, hidden) = model
                    .jepa_forward(&previous_state, &input)
                    .expect("enabled JEPA component has parameters");
                for c in 0..h {
                    x[c] += predicted_state[c];
                }
                jepa_state = predicted_state;
                caches[t].jepa = Some(JepaStepCache {
                    state: previous_state,
                    input,
                    hidden,
                });
            }
            let mut logits = vec![0.0; output_vocab];
            matvec_dense(
                mat_of(role_i, head_idx),
                cfg.vocab,
                h,
                &x,
                &mut logits[..cfg.vocab],
            );
            for i in 0..cfg.vocab {
                logits[i] += model.params[model.head.b_off + i];
            }
            if has_byte_fallback_targets {
                let encoder = model
                    .common_input_encoder
                    .as_ref()
                    .expect("byte output fallback requires a common input encoder");
                for byte in 0..256 {
                    let offset = byte * h;
                    logits[cfg.vocab + byte] = encoder.embeddings[offset..offset + h]
                        .iter()
                        .zip(&x)
                        .map(|(weight, hidden)| weight * hidden)
                        .sum();
                }
            }
            logits_all.push(logits);
            x_final.push(x);
        }
        // ---- head gradients + loss
        // Per-example loss normalization: each example contributes equally
        // regardless of answer length. Token-normalized gradients let long
        // code-patch answers dominate short arithmetic/copy/tool answers,
        // which starved those families (exact-match 0) in earlier runs.
        let masked = (0..t_len)
            .filter(|&t| ex.mask.get(t + 1).copied().unwrap_or(false))
            .count()
            .max(1);
        let ex_scale = 1.0 / masked as f32;
        // The output-head kernel owns only d(logits) production. Loss
        // reporting, matrix gradients, and the rest of sequence backprop
        // continue to use the reference CPU equations below.
        let gpu_dlogits = if prefer_gpu_head_gradient {
            let active: Vec<bool> = (0..t_len)
                .map(|t| ex.mask.get(t + 1).copied().unwrap_or(false))
                .collect();
            let targets: Vec<usize> = (0..t_len).map(|t| ex.tokens[t + 1] as usize).collect();
            let mut teacher = vec![0.0f32; t_len * output_vocab];
            let mut has_teacher = vec![false; t_len];
            if let Some(soft) = soft {
                for t in 0..t_len {
                    if let Some((_, topk)) = soft
                        .get(ex_idx)
                        .and_then(|rows| rows.iter().find(|(pos, _)| *pos == t))
                    {
                        let qsum: f32 = topk.iter().map(|(_, q)| *q).sum();
                        if qsum > 0.0 {
                            has_teacher[t] = true;
                            for (token, q) in topk {
                                teacher[t * output_vocab + *token] += *q / qsum;
                            }
                        }
                    }
                }
            }
            let logits: Vec<f32> = logits_all.iter().flatten().copied().collect();
            let result = crate::gpu::head_dlogits_with_fallback(
                &logits,
                t_len,
                output_vocab,
                &targets,
                &active,
                &teacher,
                &has_teacher,
                ex_scale,
                kl_weight,
                true,
            );
            #[cfg(test)]
            if let Ok(result) = &result {
                webgpu_head_gradient_used |= result.used_webgpu_dispatch;
            }
            result
                .ok()
                .filter(|result| result.used_webgpu_dispatch)
                .map(|result| result.values)
        } else {
            None
        };
        let mut dx_top: Vec<Vec<f32>> = vec![vec![0.0; h]; t_len];
        for t in 0..t_len {
            if !ex.mask.get(t + 1).copied().unwrap_or(false) {
                continue;
            }
            let logits = &logits_all[t];
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0.0f64;
            let mut probs = vec![0.0f32; output_vocab];
            for i in 0..output_vocab {
                probs[i] = (logits[i] - max).exp();
                sum += probs[i] as f64;
            }
            let target = ex.tokens[t + 1] as usize;
            loss += -((probs[target] as f64 / sum).max(1e-12)).ln();
            tokens += 1;
            let mut dlogits = if let Some(gpu_dlogits) = &gpu_dlogits {
                gpu_dlogits[t * output_vocab..(t + 1) * output_vocab].to_vec()
            } else {
                let mut dlogits = vec![0.0f32; output_vocab];
                for i in 0..output_vocab {
                    dlogits[i] = probs[i] / sum as f32;
                }
                dlogits[target] -= 1.0;
                for value in &mut dlogits {
                    *value *= ex_scale;
                }
                dlogits
            };
            // Teacher distillation: KL(student || teacher top-k) gradient
            // is p - q on the teacher support (q renormalized), weighted.
            if let Some(soft) = soft {
                if let Some((_, topk)) = soft
                    .get(ex_idx)
                    .and_then(|v| v.iter().find(|(pos, _)| *pos == t))
                {
                    let qsum: f32 = topk.iter().map(|(_, q)| *q).sum();
                    if qsum > 0.0 {
                        if gpu_dlogits.is_none() {
                            for i in 0..output_vocab {
                                dlogits[i] += kl_weight * ex_scale * probs[i] / sum as f32;
                            }
                        }
                        for (tok, q) in topk {
                            let qn = q / qsum;
                            if gpu_dlogits.is_none() {
                                dlogits[*tok as usize] -= kl_weight * ex_scale * qn;
                            }
                            loss += kl_weight as f64
                                * (-(qn as f64)
                                    * ((probs[*tok as usize] as f64 / sum).max(1e-12)).ln());
                        }
                    }
                }
            }
            let head_grad = crate::gpu_dense_backward::dense_backward_with_fallback(
                &x_final[t],
                mat_of(role_i, head_idx),
                &dlogits[..cfg.vocab],
                1,
                h,
                cfg.vocab,
                prefer_gpu_head_gradient,
            )
            .expect("valid output-head dense backward tensors");
            #[cfg(test)]
            {
                webgpu_dense_backward_used |= head_grad.used_webgpu_dispatch;
            }
            for r in 0..cfg.vocab {
                grad[model.head.b_off + r] += head_grad.db[r];
            }
            for (destination, contribution) in
                dw_roles[role_i][head_idx].iter_mut().zip(head_grad.dw)
            {
                *destination += contribution;
            }
            dx_top[t].copy_from_slice(&head_grad.dx);
            if has_byte_fallback_targets {
                let encoder = model
                    .common_input_encoder
                    .as_ref()
                    .expect("byte output fallback requires a common input encoder");
                let encoder_grad = common_input_grad
                    .as_mut()
                    .expect("byte output fallback requires common-input gradients");
                for byte in 0..256 {
                    let d_byte = dlogits[cfg.vocab + byte];
                    let offset = byte * h;
                    for dim in 0..h {
                        dx_top[t][dim] += d_byte * encoder.embeddings[offset + dim];
                        encoder_grad[offset + dim] += d_byte * x_final[t][dim];
                    }
                }
            }
        }
        // ---- backward (stop-gradient state carry)
        let mut dx_in: Vec<Vec<Vec<f32>>> = (0..eff).map(|_| vec![vec![0.0; h]; t_len]).collect();
        let mut dcond_raw = vec![0.0f32; 2 * cfg.layers];
        let mut dx_after_ttt = vec![vec![0.0f32; h]; t_len];
        let mut d_jepa_state_next = if model.jepa_enabled() {
            vec![0.0; h]
        } else {
            Vec::new()
        };
        for t in (0..t_len).rev() {
            let mut dx_for_ttt = dx_top[t].clone();
            if let Some(jepa_cache) = caches[t].jepa.as_ref() {
                let d_output: Vec<f32> = dx_top[t]
                    .iter()
                    .zip(&d_jepa_state_next)
                    .map(|(local, future)| local + future)
                    .collect();
                let (d_input, d_state, used_webgpu) = jepa_backward(
                    model,
                    jepa_cache,
                    &d_output,
                    &mut grad,
                    prefer_gpu_head_gradient,
                );
                #[cfg(test)]
                {
                    webgpu_active_jepa_used |= used_webgpu;
                }
                let _ = used_webgpu;
                for c in 0..h {
                    dx_for_ttt[c] += d_input[c];
                }
                d_jepa_state_next = d_state;
            }
            dx_after_ttt[t] = dx_for_ttt;
        }
        if let (Some(mixer), Some(cache)) = (model.ttt_hidden_state.as_ref(), ttt_cache.as_ref()) {
            let mut gradients = mixer.backward(cache, &dx_after_ttt);
            let input_gradients = std::mem::take(&mut gradients.inputs);
            for t in 0..t_len {
                for c in 0..h {
                    dx_after_ttt[t][c] += input_gradients[t][c];
                }
            }
            if let Some(total) = ttt_grad_total.as_mut() {
                total.accumulate_parameters(&gradients);
            } else {
                ttt_grad_total = Some(gradients);
            }
        }
        for t in (0..t_len).rev() {
            let dx_top_jepa = dx_after_ttt[t].clone();
            for e in (0..eff).rev() {
                let l = e % cfg.layers;
                let iter = e / cfg.layers;
                let comp = component_of(e);
                let cache = &caches[t].comps[e];
                let mut dx_next = if e + 1 < eff {
                    dx_in[e + 1][t].clone()
                } else {
                    dx_top_jepa.clone()
                };
                let (gate_off, cand_scale) = cond[e];
                let _ = gate_off;
                let comp_scale = model.params[model.comp_scale_off + comp];
                let scale = comp_scale * cand_scale;
                // residual + scale grads
                let mut dout = vec![0.0; h];
                let mut dscale_total = 0.0f32;
                for c in 0..h {
                    dout[c] = dx_next[c] * scale;
                    dscale_total += dx_next[c] * cache.out[c];
                }
                grad[model.comp_scale_off + comp] += dscale_total * cand_scale;
                let outs = 2 * cfg.layers;
                let tanh_raw = (raw[2 * l + 1]
                    + model.params[model.iter_off + iter * outs + 2 * l + 1])
                    .tanh();
                let dscale_raw = dscale_total * comp_scale * 0.5 * (1.0 - tanh_raw * tanh_raw);
                dcond_raw[2 * l + 1] += dscale_raw;
                grad[model.iter_off + iter * outs + 2 * l + 1] += dscale_raw;
                // component backward -> dinp
                let mut dinp = vec![0.0; h];
                if comp == COMP_ROSA_SULORA {
                    let rosa_end = model.rosa_off
                        + crate::gpu_rosa_sulora_backward::ROSA_CHANNELS
                            * crate::gpu_rosa_sulora_backward::ROSA_PATTERNS
                            * crate::gpu_rosa_sulora_backward::ROSA_CODE_DIM;
                    let sulora_end = model.sulora_off
                        + crate::gpu_rosa_sulora_backward::SULORA_EXPERTS
                            * crate::gpu_rosa_sulora_backward::SULORA_DIM;
                    let backward = crate::gpu_rosa_sulora_backward::backward_with_fallback(
                        &crate::gpu_rosa_sulora_backward::Inputs {
                            hidden: h,
                            seed: cfg.seed,
                            patterns: &cache.patterns,
                            dout: &dout,
                            router_weights: &cache.router_w,
                            sulora_z: &cache.sulora_z,
                            projection_input: &cache.inp,
                            rosa_codes: &model.params[model.rosa_off..rosa_end],
                            sulora_weights: &model.params[model.sulora_off..sulora_end],
                            router_matrix: mat_of(role_i, 12),
                        },
                        prefer_gpu_head_gradient,
                    )
                    .expect("validated ROSA/SuLoRA backward tensors");
                    #[cfg(test)]
                    {
                        webgpu_rosa_sulora_backward_used |= backward.used_webgpu_dispatch;
                    }
                    for (destination, contribution) in grad[model.rosa_off..rosa_end]
                        .iter_mut()
                        .zip(backward.gradients.rosa_codes)
                    {
                        *destination += contribution;
                    }
                    for (destination, contribution) in grad[model.sulora_off..sulora_end]
                        .iter_mut()
                        .zip(backward.gradients.sulora_weights)
                    {
                        *destination += contribution;
                    }
                    for r in 0..crate::gpu_rosa_sulora_backward::SULORA_EXPERTS {
                        grad[specs[12].b_off + r] += backward.gradients.router_logits[r];
                    }
                    for (destination, contribution) in dw_roles[role_i][12]
                        .iter_mut()
                        .zip(backward.gradients.router_matrix)
                    {
                        *destination += contribution;
                    }
                    dinp.copy_from_slice(&backward.gradients.d_input);
                    let _ = backward.used_webgpu_dispatch;
                } else {
                    // Matrix-state component backward (local step only).
                    let base = comp * 4;
                    let kind = match comp {
                        COMP_STATE_MATRIX => crate::gpu_matrix_recurrence_backward::MatrixRecurrenceKind::CompStateMatrix,
                        COMP_TTT => crate::gpu_matrix_recurrence_backward::MatrixRecurrenceKind::CompTtt,
                        _ => crate::gpu_matrix_recurrence_backward::MatrixRecurrenceKind::CompGatedDelta,
                    };
                    let decay = sigmoid(cache.gate[0]);
                    let write = sigmoid(cache.gate[1]);
                    let eta = 0.25 * sigmoid(model.params[model.eta_off]);
                    let mut dq = vec![0.0; h];
                    let mut dk = vec![0.0; h];
                    let mut dv = vec![0.0; h];
                    let mut ddecay = 0.0f32;
                    let mut dwrite = 0.0f32;
                    let mut deta = 0.0f32;
                    for head in 0..cfg.heads {
                        let off = head * dh;
                        let s_off = head * dh * dh;
                        let backward =
                            crate::gpu_matrix_recurrence_backward::matrix_recurrence_backward(
                                kind,
                                dh,
                                &cache.q[off..off + dh],
                                &cache.k[off..off + dh],
                                &cache.v[off..off + dh],
                                &cache.s_prev[s_off..s_off + dh * dh],
                                decay,
                                write,
                                eta,
                                &dout[off..off + dh],
                                prefer_gpu_head_gradient,
                            )
                            .expect("validated local matrix-recurrence backward tensors");
                        #[cfg(test)]
                        {
                            webgpu_matrix_recurrence_used |= backward.used_webgpu_dispatch;
                        }
                        dq[off..off + dh].copy_from_slice(&backward.dq);
                        dk[off..off + dh].copy_from_slice(&backward.dk);
                        dv[off..off + dh].copy_from_slice(&backward.dv);
                        ddecay += backward.ddecay;
                        dwrite += backward.dwrite;
                        deta += backward.deta;
                        let _ = backward.used_webgpu_dispatch;
                    }
                    if comp == COMP_TTT {
                        let sig = sigmoid(model.params[model.eta_off]);
                        grad[model.eta_off] += deta * 0.25 * sig * (1.0 - sig);
                    }
                    let dgate = [
                        ddecay * decay * (1.0 - decay),
                        dwrite * write * (1.0 - write),
                    ];
                    dcond_raw[2 * l] += dgate[0];
                    grad[model.iter_off + iter * outs + 2 * l] += dgate[0];
                    // q/k/v/gate matrix grads + dinp
                    let grads_in: [(usize, &Vec<f32>); 3] =
                        [(base, &dq), (base + 1, &dk), (base + 2, &dv)];
                    for (idx, dy) in grads_in {
                        for r in 0..h {
                            grad[specs[idx].b_off + r] += dy[r];
                            let row = &mut dw_roles[role_i][idx][r * h..(r + 1) * h];
                            for c in 0..h {
                                row[c] += dy[r] * cache.inp[c];
                            }
                        }
                        let mut tmp = vec![0.0; h];
                        matvec_t_dense(mat_of(role_i, idx), h, h, dy, &mut tmp);
                        for c in 0..h {
                            dinp[c] += tmp[c];
                        }
                    }
                    for r in 0..2 {
                        grad[specs[base + 3].b_off + r] += dgate[r];
                        let row = &mut dw_roles[role_i][base + 3][r * h..(r + 1) * h];
                        for c in 0..h {
                            row[c] += dgate[r] * cache.inp[c];
                        }
                    }
                    let mut tmp = vec![0.0; h];
                    matvec_t_dense(mat_of(role_i, base + 3), 2, h, &dgate, &mut tmp);
                    for c in 0..h {
                        dinp[c] += tmp[c];
                    }
                }
                // conv + norm backward; residual path into dx_in[e]
                for c in 0..h {
                    grad[model.norm_off + c] += dinp[c] * cache.x_in[c];
                    dx_in[e][t][c] += dx_next[c] + dinp[c] * model.params[model.norm_off + c];
                    for s_ in 0..cfg.conv_width {
                        let (src_t, src) = if s_ == 0 {
                            (t, cache.x_in[c])
                        } else if t >= s_ {
                            (t - s_, caches[t - s_].comps[e].x_in[c])
                        } else {
                            continue;
                        };
                        grad[model.conv_off + c * cfg.conv_width + s_] += dinp[c] * src;
                        dx_in[e][src_t][c] +=
                            dinp[c] * model.params[model.conv_off + c * cfg.conv_width + s_];
                    }
                }
                let _ = &mut dx_next;
            }
            // embedding gradient (incl. loop input-injection paths)
            for c in 0..h {
                let mut dx = dx_in[0][t][c];
                let mut e = cfg.layers;
                while e < eff {
                    dx += dx_in[e][t][c];
                    e += cfg.layers;
                }
                if dx == 0.0 {
                    continue;
                }
                if let Some(input_rows) = ex.common_input_rows.as_ref() {
                    let row = input_rows[t];
                    let offset = row * h + c;
                    common_input_grad
                        .as_mut()
                        .expect("common-input example requires encoder gradients")[offset] += dx;
                    continue;
                }
                let byte = ex.tokens[t] as usize;
                let mut acc = 0.0;
                for m in 0..cfg.emb_dim {
                    acc += model.params[model.emb_off + byte * cfg.emb_dim + m]
                        * basis_trit(cfg.seed ^ 0xe1b, m, 0, c);
                }
                grad[model.emb_scale_off + c] += dx * acc;
                for m in 0..cfg.emb_dim {
                    grad[model.emb_off + byte * cfg.emb_dim + m] += dx
                        * model.params[model.emb_scale_off + c]
                        * basis_trit(cfg.seed ^ 0xe1b, m, 0, c);
                }
            }
        }
        // hypernetwork + role latent gradients
        let outs = 2 * cfg.layers;
        for o in 0..outs {
            grad[model.hyper_off + cfg.role_dim * outs + o] += dcond_raw[o];
            for d in 0..cfg.role_dim {
                grad[model.hyper_off + d * outs + o] +=
                    dcond_raw[o] * model.params[model.role_off + ex.role * cfg.role_dim + d];
                grad[model.role_off + ex.role * cfg.role_dim + d] +=
                    dcond_raw[o] * model.params[model.hyper_off + d * outs + o];
            }
        }
    }
    // Convert dense dW into procedural parameter gradients. With the
    // alpha-hypernetwork on, dW is per-role and gradients flow through
    // alpha_eff = gamma*alpha + beta*scale into alpha, the generator
    // (W1/b1/W2/b2), and the role latent.
    let mut dgate_raw = vec![0.0f32; nrole * ALPHA_SPECS * cfg.basis_k * 2];
    for role_i in 0..nrole {
        for (idx, spec) in specs.iter().enumerate() {
            let d = &dw_roles[role_i][idx];
            if cfg.dense {
                for i in 0..spec.rows * spec.cols {
                    grad[spec.w_off + i] += d[i];
                }
                continue;
            }
            for r in 0..spec.rows {
                for k in 0..cfg.basis_k {
                    let mut acc = 0.0;
                    if basis.get(idx).map(|b| !b.is_empty()).unwrap_or(false) {
                        let b = &basis[idx];
                        for c in 0..spec.cols {
                            acc += d[r * spec.cols + c]
                                * b[k * spec.rows * spec.cols + r * spec.cols + c] as f32;
                        }
                    } else {
                        for c in 0..spec.cols {
                            acc += d[r * spec.cols + c] * basis_trit(spec.seed, k, r, c);
                        }
                    }
                    if alpha_on {
                        let (gamma, _beta) = gates_by_role[role_i][idx * cfg.basis_k + k];
                        let alpha = model.params[spec.w_off + r * cfg.basis_k + k];
                        grad[spec.w_off + r * cfg.basis_k + k] += gamma * acc;
                        let gi = (role_i * ALPHA_SPECS + idx) * cfg.basis_k + k;
                        dgate_raw[gi * 2] += acc * alpha;
                        dgate_raw[gi * 2 + 1] += acc * KeimModel::alpha_scale(spec);
                    } else {
                        grad[spec.w_off + r * cfg.basis_k + k] += acc;
                    }
                }
                for j in 0..cfg.rank {
                    let mut acc = 0.0;
                    for c in 0..spec.cols {
                        acc += d[r * spec.cols + c] * model.params[spec.v_off + c * cfg.rank + j];
                    }
                    grad[spec.u_off + r * cfg.rank + j] += acc;
                }
            }
            for c in 0..spec.cols {
                for j in 0..cfg.rank {
                    let mut acc = 0.0;
                    for r in 0..spec.rows {
                        acc += d[r * spec.cols + c] * model.params[spec.u_off + r * cfg.rank + j];
                    }
                    grad[spec.v_off + c * cfg.rank + j] += acc;
                }
            }
        }
    }
    if alpha_on {
        // Backprop generator: gamma=1+tanh(g), beta=tanh(b),
        // hid=tanh(W1 latent + b1), [g;b]=W2 hid + b2.
        let r_ = cfg.alpha_hyper_rank;
        let outs = 2 * ALPHA_SPECS * cfg.basis_k;
        let base = model.alpha_hyper_off;
        let w2 = base + cfg.role_dim * r_ + r_;
        let b2 = w2 + r_ * outs;
        for role in 0..cfg.roles.max(1) {
            let latent: Vec<f32> =
                model.params[model.role_off + role * cfg.role_dim..][..cfg.role_dim].to_vec();
            let mut hid = vec![0.0f32; r_];
            for j in 0..r_ {
                let mut acc = model.params[base + cfg.role_dim * r_ + j];
                for d in 0..cfg.role_dim {
                    acc += latent[d] * model.params[base + d * r_ + j];
                }
                hid[j] = acc.tanh();
            }
            let mut dhid = vec![0.0f32; r_];
            for i in 0..ALPHA_SPECS * cfg.basis_k {
                let (gamma, beta) = gates_by_role[role][i];
                let gi = (role * ALPHA_SPECS * cfg.basis_k + i) * 2;
                let dg = dgate_raw[gi] * (1.0 - (gamma - 1.0) * (gamma - 1.0));
                let db = dgate_raw[gi + 1] * (1.0 - beta * beta);
                grad[b2 + 2 * i] += dg;
                grad[b2 + 2 * i + 1] += db;
                for j in 0..r_ {
                    grad[w2 + j * outs + 2 * i] += dg * hid[j];
                    grad[w2 + j * outs + 2 * i + 1] += db * hid[j];
                    dhid[j] += dg * model.params[w2 + j * outs + 2 * i]
                        + db * model.params[w2 + j * outs + 2 * i + 1];
                }
            }
            for j in 0..r_ {
                let dpre = dhid[j] * (1.0 - hid[j] * hid[j]);
                grad[base + cfg.role_dim * r_ + j] += dpre;
                for d in 0..cfg.role_dim {
                    grad[base + d * r_ + j] += dpre * latent[d];
                    grad[model.role_off + role * cfg.role_dim + d] +=
                        dpre * model.params[base + d * r_ + j];
                }
            }
        }
    }
    BatchGrad {
        loss,
        tokens,
        examples: examples.len(),
        grad,
        common_input_grad,
        ttt_grad: ttt_grad_total,
        #[cfg(test)]
        webgpu_head_gradient_used,
        #[cfg(test)]
        webgpu_dense_backward_used,
        #[cfg(test)]
        webgpu_active_jepa_used,
        #[cfg(test)]
        webgpu_matrix_recurrence_used,
        #[cfg(test)]
        webgpu_rosa_sulora_backward_used,
    }
}

pub struct TrainReport {
    pub steps: usize,
    pub final_loss: f64,
    pub tokens: usize,
    pub seconds: f64,
    /// (step, train batch loss, held-out loss) at each eval point.
    pub curve: Vec<(usize, f64, f64)>,
    pub best_step: usize,
    pub best_heldout_loss: f64,
    pub final_heldout_loss: f64,
    pub best_params: Vec<f32>,
}

fn gpu_adam_hardware_available() -> bool {
    let info = crate::gpu::probe();
    info.available && !info.device_type.eq_ignore_ascii_case("cpu")
}

/// Apply Adam to already averaged/clipped gradients. On GPU failure, the
/// optimizer helper falls back to its CPU oracle; `false` means the request
/// could not be applied and the caller should use its original CPU update.
fn apply_prepared_adam_with_gpu(
    parameters: &mut Vec<f32>,
    first_moment: &mut Vec<f32>,
    second_moment: &mut Vec<f32>,
    gradient: &[f32],
    learning_rate: f32,
    step: usize,
) -> bool {
    let Ok(step) = u32::try_from(step) else {
        return false;
    };
    let Ok(update) = crate::gpu::AdamUpdate::keimkern(learning_rate, step) else {
        return false;
    };
    let mut state = crate::gpu::AdamState {
        parameters: std::mem::take(parameters),
        first_moment: std::mem::take(first_moment),
        second_moment: std::mem::take(second_moment),
    };
    match crate::gpu::adam_update_with_fallback(&mut state, gradient, update) {
        Ok(_) => {
            *parameters = state.parameters;
            *first_moment = state.first_moment;
            *second_moment = state.second_moment;
            true
        }
        Err(_) => {
            *parameters = state.parameters;
            *first_moment = state.first_moment;
            *second_moment = state.second_moment;
            false
        }
    }
}

fn apply_ttt_adam_with_gpu(
    mixer: &mut TttHiddenStateMixer,
    gradients: &TttHiddenStateGradients,
    adam_m: &mut Vec<f32>,
    adam_v: &mut Vec<f32>,
    step: usize,
    learning_rate: f32,
    gpu_enabled: bool,
) -> bool {
    if !gpu_enabled {
        return false;
    }
    let mut parameters = mixer.parameter_values();
    let mut gradient = gradients.parameter_values();
    for value in &mut gradient {
        *value = value.clamp(-5.0, 5.0);
    }
    if !apply_prepared_adam_with_gpu(
        &mut parameters,
        adam_m,
        adam_v,
        &gradient,
        learning_rate,
        step,
    ) {
        return false;
    }
    mixer
        .set_parameter_values(&parameters)
        .expect("TTT optimizer parameter layout is stable");
    mixer.clamp_inner_learning_rate();
    true
}

/// Warmup (3% of steps) then cosine decay to 5% of peak LR.
fn lr_at(step: usize, steps: usize, lr: f32) -> f32 {
    let warm = ((steps as f32 * 0.03) as usize).max(1);
    if step <= warm {
        lr * step as f32 / warm as f32
    } else {
        let frac = (step - warm) as f32 / (steps - warm).max(1) as f32;
        lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()))
    }
}

pub fn train(
    model: &mut KeimModel,
    pool: &[Example],
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    log_every: usize,
) -> TrainReport {
    train_impl(
        model, pool, steps, batch, lr, seed, log_every, None, 0, false, None,
    )
}

/// Train with periodic held-out evaluation and best-checkpoint selection:
/// evaluates held-out loss every `eval_every` steps (and at the end),
/// records the curve in the report, and restores the best-held-out
/// parameters at the end when `restore_best` is set. Final held-out loss
/// is reported separately so best-vs-final is never cherry-picked away.
pub fn train_with_eval(
    model: &mut KeimModel,
    pool: &[Example],
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    log_every: usize,
    eval_pool: &[Example],
    eval_every: usize,
    restore_best: bool,
    ckpt_path: Option<&str>,
) -> TrainReport {
    train_impl(
        model,
        pool,
        steps,
        batch,
        lr,
        seed,
        log_every,
        Some(eval_pool),
        eval_every,
        restore_best,
        None,
    )
}

/// Like train_with_eval, but writes the best-so-far checkpoint to
/// `ckpt_path` at every held-out improvement, so a crash/restart never
/// loses the best checkpoint. Requires model.tokenizer to be set.
#[allow(clippy::too_many_arguments)]
pub fn train_with_eval_ckpt(
    model: &mut KeimModel,
    pool: &[Example],
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    log_every: usize,
    eval_pool: &[Example],
    eval_every: usize,
    ckpt_path: &str,
) -> TrainReport {
    train_impl(
        model,
        pool,
        steps,
        batch,
        lr,
        seed,
        log_every,
        Some(eval_pool),
        eval_every,
        false,
        Some(ckpt_path),
    )
}

/// Average and clip all parameter-gradient groups together. Keeping the TTT
/// parameters in the same packed vector preserves the trainer's existing
/// global-norm boundary while allowing a safe GPU reduction.
fn normalize_and_clip_training_gradients(
    grad: &mut [f32],
    common_input_grad: &mut [f32],
    ttt_grad: Option<&mut TttHiddenStateGradients>,
    divisor: f32,
    use_gpu: bool,
) {
    let ttt_len = ttt_grad
        .as_ref()
        .map_or(0, |gradients| gradients.parameter_values().len());
    let mut packed = Vec::with_capacity(grad.len() + common_input_grad.len() + ttt_len);
    packed.extend_from_slice(grad);
    packed.extend_from_slice(common_input_grad);
    if let Some(gradients) = ttt_grad.as_ref() {
        packed.extend(gradients.parameter_values());
    }
    let gpu_applied = use_gpu
        && crate::gpu::try_normalize_clip_gradient_cached(&mut packed, divisor, 5.0).is_ok();
    if !gpu_applied {
        crate::gpu::cpu_normalize_clip_gradient(&mut packed, divisor, 5.0)
            .expect("active training gradients have valid normalization controls");
    }
    let model_end = grad.len();
    let common_end = model_end + common_input_grad.len();
    grad.copy_from_slice(&packed[..model_end]);
    common_input_grad.copy_from_slice(&packed[model_end..common_end]);
    if let Some(gradients) = ttt_grad {
        gradients
            .set_parameter_values(&packed[common_end..])
            .expect("packed TTT gradient length matches its parameter layout");
    }
}

fn train_impl(
    model: &mut KeimModel,
    pool: &[Example],
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    log_every: usize,
    eval_pool: Option<&[Example]>,
    eval_every: usize,
    restore_best: bool,
    ckpt_path: Option<&str>,
) -> TrainReport {
    let start = Instant::now();
    let mut rng = Rng::new(seed);
    let n = model.params.len();
    let gpu_adam_enabled = gpu_adam_hardware_available();
    let mut adam_m = vec![0.0f32; n];
    let mut adam_v = vec![0.0f32; n];
    let common_input_n = model
        .common_input_encoder
        .as_ref()
        .map_or(0, |encoder| encoder.embeddings.len());
    let mut common_input_adam_m = vec![0.0f32; common_input_n];
    let mut common_input_adam_v = vec![0.0f32; common_input_n];
    let ttt_n = model
        .ttt_hidden_state
        .as_ref()
        .map_or(0, TttHiddenStateMixer::parameter_count);
    let mut ttt_adam_m = vec![0.0f32; ttt_n];
    let mut ttt_adam_v = vec![0.0f32; ttt_n];
    let mut last_loss = f64::NAN;
    let mut total_tokens = 0usize;
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(4);
    let max_loops = model.cfg.loops.max(1);
    let basis = model.basis_cache();
    let mut curve: Vec<(usize, f64, f64)> = Vec::new();
    let mut best_step = steps;
    let mut best_heldout = f64::INFINITY;
    let mut best_params: Vec<f32> = Vec::new();
    let mut best_common_input_encoder: Option<CommonInputEncoder> = None;
    let mut best_ttt_hidden_state: Option<TttHiddenStateMixer> = None;
    let mut final_heldout = f64::NAN;
    for step in 1..=steps {
        if model.cfg.random_loops && max_loops > 1 {
            model.cfg.loops = 1 + rng.below(max_loops);
        }
        let examples: Vec<Example> = (0..batch)
            .map(|_| pool[rng.below(pool.len())].clone())
            .collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = model.materialize_role_mats(&basis);
        let chunk = (batch + threads - 1) / threads;
        let results: Vec<BatchGrad> = std::thread::scope(|scope| {
            let handles: Vec<_> = examples
                .chunks(chunk)
                .map(|part| {
                    scope.spawn(|| {
                        batch_grad(model, &mats, &basis, part, None, 0.0, gpu_adam_enabled)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut grad = vec![0.0f32; n];
        let mut loss = 0.0;
        let mut tokens = 0usize;
        let mut n_examples = 0usize;
        let mut common_input_grad = vec![0.0f32; common_input_n];
        let mut ttt_grad: Option<TttHiddenStateGradients> = None;
        for r in results {
            loss += r.loss;
            tokens += r.tokens;
            n_examples += r.examples;
            for i in 0..n {
                grad[i] += r.grad[i];
            }
            if let Some(batch_common_grad) = r.common_input_grad {
                for (total, value) in common_input_grad.iter_mut().zip(batch_common_grad) {
                    *total += value;
                }
            }
            if let Some(batch_ttt_grad) = r.ttt_grad {
                if let Some(total) = ttt_grad.as_mut() {
                    total.accumulate_parameters(&batch_ttt_grad);
                } else {
                    ttt_grad = Some(batch_ttt_grad);
                }
            }
        }
        if tokens == 0 {
            continue;
        }
        total_tokens += tokens;
        last_loss = loss / tokens as f64;
        // Gradients are per-example normalized in batch_grad; average over
        // examples so short-answer families are not token-starved.
        normalize_and_clip_training_gradients(
            &mut grad,
            &mut common_input_grad,
            ttt_grad.as_mut(),
            n_examples.max(1) as f32,
            gpu_adam_enabled,
        );
        let cur_lr = lr_at(step, steps, lr);
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let model_adam_applied = gpu_adam_enabled
            && apply_prepared_adam_with_gpu(
                &mut model.params,
                &mut adam_m,
                &mut adam_v,
                &grad,
                cur_lr,
                step,
            );
        if !model_adam_applied {
            for i in 0..n {
                adam_m[i] = b1 * adam_m[i] + (1.0 - b1) * grad[i];
                adam_v[i] = b2 * adam_v[i] + (1.0 - b2) * grad[i] * grad[i];
                let mhat = adam_m[i] / bc1;
                let vhat = adam_v[i] / bc2;
                model.params[i] -= cur_lr * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * model.params[i]);
            }
        }
        if let Some(encoder) = model.common_input_encoder.as_mut() {
            let common_adam_applied = gpu_adam_enabled
                && apply_prepared_adam_with_gpu(
                    &mut encoder.embeddings,
                    &mut common_input_adam_m,
                    &mut common_input_adam_v,
                    &common_input_grad,
                    cur_lr,
                    step,
                );
            if !common_adam_applied {
                for i in 0..common_input_n {
                    common_input_adam_m[i] =
                        b1 * common_input_adam_m[i] + (1.0 - b1) * common_input_grad[i];
                    common_input_adam_v[i] = b2 * common_input_adam_v[i]
                        + (1.0 - b2) * common_input_grad[i] * common_input_grad[i];
                    let mhat = common_input_adam_m[i] / bc1;
                    let vhat = common_input_adam_v[i] / bc2;
                    encoder.embeddings[i] -=
                        cur_lr * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * encoder.embeddings[i]);
                }
            }
        }
        if let (Some(mixer), Some(ttt_grad)) = (model.ttt_hidden_state.as_mut(), ttt_grad.as_ref())
        {
            let ttt_adam_applied = apply_ttt_adam_with_gpu(
                mixer,
                ttt_grad,
                &mut ttt_adam_m,
                &mut ttt_adam_v,
                step,
                cur_lr,
                gpu_adam_enabled,
            );
            if !ttt_adam_applied {
                mixer.apply_adam_gradients(
                    ttt_grad,
                    &mut ttt_adam_m,
                    &mut ttt_adam_v,
                    step,
                    cur_lr,
                );
            }
            model.ttt_e2e_training_steps = model.ttt_e2e_training_steps.saturating_add(1);
        }
        if log_every > 0 && (step % log_every == 0 || step == 1) {
            eprintln!(
                "step {step}/{steps} loss {last_loss:.4} tokens {tokens} elapsed {:.1}s",
                start.elapsed().as_secs_f64()
            );
        }
        if model.jepa_enabled() {
            model.jepa_training_steps = model.jepa_training_steps.saturating_add(1);
        }
        if let Some(ep) = eval_pool {
            if eval_every > 0 && (step % eval_every == 0 || step == steps) {
                model.cfg.loops = max_loops;
                let (hl, _) = eval_loss_fast(model, ep);
                curve.push((step, last_loss, hl));
                if hl < best_heldout {
                    best_heldout = hl;
                    best_step = step;
                    best_params = model.params.clone();
                    best_common_input_encoder = model.common_input_encoder.clone();
                    best_ttt_hidden_state = model.ttt_hidden_state.clone();
                    if let Some(path) = ckpt_path {
                        match save_checkpoint(model, path) {
                            Ok(bytes) => {
                                eprintln!("  checkpoint saved {path} ({bytes} B) best@{step}")
                            }
                            Err(e) => eprintln!("  checkpoint save failed: {e}"),
                        }
                    }
                }
                if step == steps {
                    final_heldout = hl;
                }
                eprintln!("  eval step {step} heldout {hl:.4} best {best_heldout:.4}@{best_step}");
            }
        }
    }
    model.cfg.loops = max_loops;
    if restore_best && !best_params.is_empty() {
        model.params = best_params.clone();
        if let Some(best_encoder) = best_common_input_encoder {
            model.common_input_encoder = Some(best_encoder);
        }
        if let Some(best_ttt) = best_ttt_hidden_state {
            model.ttt_hidden_state = Some(best_ttt);
        }
    }
    TrainReport {
        steps,
        final_loss: last_loss,
        tokens: total_tokens,
        seconds: start.elapsed().as_secs_f64(),
        curve,
        best_step,
        best_heldout_loss: if best_heldout.is_finite() {
            best_heldout
        } else {
            f64::NAN
        },
        final_heldout_loss: final_heldout,
        best_params: if restore_best {
            Vec::new()
        } else {
            best_params
        },
    }
}

/// Teacher distillation: CE to teacher answer tokens (in Example mask) +
/// kl_weight * KL to teacher top-k logits where present. Teacher may be a
/// larger KeimKern checkpoint or an external model via teacher JSONL.
pub fn train_distill(
    model: &mut KeimModel,
    pool: &[(Example, SoftTargets)],
    kl_weight: f32,
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    log_every: usize,
) -> TrainReport {
    let start = Instant::now();
    let mut rng = Rng::new(seed);
    let n = model.params.len();
    let gpu_adam_enabled = gpu_adam_hardware_available();
    let mut adam_m = vec![0.0f32; n];
    let mut adam_v = vec![0.0f32; n];
    let common_input_n = model
        .common_input_encoder
        .as_ref()
        .map_or(0, |encoder| encoder.embeddings.len());
    let mut common_input_adam_m = vec![0.0f32; common_input_n];
    let mut common_input_adam_v = vec![0.0f32; common_input_n];
    let ttt_n = model
        .ttt_hidden_state
        .as_ref()
        .map_or(0, TttHiddenStateMixer::parameter_count);
    let mut ttt_adam_m = vec![0.0f32; ttt_n];
    let mut ttt_adam_v = vec![0.0f32; ttt_n];
    let mut last_loss = f64::NAN;
    let mut total_tokens = 0usize;
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(4);
    let max_loops = model.cfg.loops.max(1);
    let basis = model.basis_cache();
    for step in 1..=steps {
        if model.cfg.random_loops && max_loops > 1 {
            model.cfg.loops = 1 + rng.below(max_loops);
        }
        let picked: Vec<(Example, SoftTargets)> = (0..batch)
            .map(|_| pool[rng.below(pool.len())].clone())
            .collect();
        let examples: Vec<Example> = picked.iter().map(|(e, _)| e.clone()).collect();
        let soft: Vec<SoftTargets> = picked.into_iter().map(|(_, s)| s).collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = model.materialize_role_mats(&basis);
        let chunk = (batch + threads - 1) / threads;
        let results: Vec<BatchGrad> = std::thread::scope(|scope| {
            let handles: Vec<_> = examples
                .chunks(chunk)
                .zip(soft.chunks(chunk))
                .map(|(part, spart)| {
                    scope.spawn(|| {
                        batch_grad(
                            model,
                            &mats,
                            &basis,
                            part,
                            Some(spart),
                            kl_weight,
                            gpu_adam_enabled,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut grad = vec![0.0f32; n];
        let mut loss = 0.0;
        let mut tokens = 0usize;
        let mut n_examples = 0usize;
        let mut common_input_grad = vec![0.0f32; common_input_n];
        let mut ttt_grad: Option<TttHiddenStateGradients> = None;
        for r in results {
            loss += r.loss;
            tokens += r.tokens;
            n_examples += r.examples;
            for i in 0..n {
                grad[i] += r.grad[i];
            }
            if let Some(batch_common_grad) = r.common_input_grad {
                for (total, value) in common_input_grad.iter_mut().zip(batch_common_grad) {
                    *total += value;
                }
            }
            if let Some(batch_ttt_grad) = r.ttt_grad {
                if let Some(total) = ttt_grad.as_mut() {
                    total.accumulate_parameters(&batch_ttt_grad);
                } else {
                    ttt_grad = Some(batch_ttt_grad);
                }
            }
        }
        if tokens == 0 {
            continue;
        }
        total_tokens += tokens;
        last_loss = loss / tokens as f64;
        // Gradients are per-example normalized in batch_grad; average over
        // examples so short-answer families are not token-starved.
        normalize_and_clip_training_gradients(
            &mut grad,
            &mut common_input_grad,
            ttt_grad.as_mut(),
            n_examples.max(1) as f32,
            gpu_adam_enabled,
        );
        let cur_lr = lr_at(step, steps, lr);
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let model_adam_applied = gpu_adam_enabled
            && apply_prepared_adam_with_gpu(
                &mut model.params,
                &mut adam_m,
                &mut adam_v,
                &grad,
                cur_lr,
                step,
            );
        if !model_adam_applied {
            for i in 0..n {
                adam_m[i] = b1 * adam_m[i] + (1.0 - b1) * grad[i];
                adam_v[i] = b2 * adam_v[i] + (1.0 - b2) * grad[i] * grad[i];
                let mhat = adam_m[i] / bc1;
                let vhat = adam_v[i] / bc2;
                model.params[i] -= cur_lr * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * model.params[i]);
            }
        }
        if let Some(encoder) = model.common_input_encoder.as_mut() {
            let common_adam_applied = gpu_adam_enabled
                && apply_prepared_adam_with_gpu(
                    &mut encoder.embeddings,
                    &mut common_input_adam_m,
                    &mut common_input_adam_v,
                    &common_input_grad,
                    cur_lr,
                    step,
                );
            if !common_adam_applied {
                for i in 0..common_input_n {
                    common_input_adam_m[i] =
                        b1 * common_input_adam_m[i] + (1.0 - b1) * common_input_grad[i];
                    common_input_adam_v[i] = b2 * common_input_adam_v[i]
                        + (1.0 - b2) * common_input_grad[i] * common_input_grad[i];
                    let mhat = common_input_adam_m[i] / bc1;
                    let vhat = common_input_adam_v[i] / bc2;
                    encoder.embeddings[i] -=
                        cur_lr * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * encoder.embeddings[i]);
                }
            }
        }
        if let (Some(mixer), Some(ttt_grad)) = (model.ttt_hidden_state.as_mut(), ttt_grad.as_ref())
        {
            let ttt_adam_applied = apply_ttt_adam_with_gpu(
                mixer,
                ttt_grad,
                &mut ttt_adam_m,
                &mut ttt_adam_v,
                step,
                cur_lr,
                gpu_adam_enabled,
            );
            if !ttt_adam_applied {
                mixer.apply_adam_gradients(
                    ttt_grad,
                    &mut ttt_adam_m,
                    &mut ttt_adam_v,
                    step,
                    cur_lr,
                );
            }
            model.ttt_e2e_training_steps = model.ttt_e2e_training_steps.saturating_add(1);
        }
        if log_every > 0 && (step % log_every == 0 || step == 1) {
            eprintln!(
                "step {step}/{steps} loss {last_loss:.4} tokens {tokens} elapsed {:.1}s",
                start.elapsed().as_secs_f64()
            );
        }
    }
    model.cfg.loops = max_loops;
    if model.jepa_enabled() && total_tokens > 0 {
        model.jepa_training_steps = model.jepa_training_steps.saturating_add(steps as u64);
    }
    TrainReport {
        steps,
        final_loss: last_loss,
        tokens: total_tokens,
        seconds: start.elapsed().as_secs_f64(),
        curve: Vec::new(),
        best_step: steps,
        best_heldout_loss: f64::NAN,
        final_heldout_loss: f64::NAN,
        best_params: Vec::new(),
    }
}

// ------------------------------------------------------- multi-teacher distill
/// One registered teacher for multi-teacher distillation. Source type is
/// descriptive metadata: "keimkern-checkpoint", "teacher-jsonl", or
/// "seedified-checkpoint" (usable as a teacher only when its outputs were
/// captured into records; KeimKern does not natively run foreign
/// architectures). Records are already-encoded examples + soft targets.
pub struct TeacherSpec {
    pub name: String,
    pub source_type: String,
    pub weight: f32,
    pub records: Vec<(Example, SoftTargets)>,
    pub heldout: Vec<Example>,
}

#[derive(Clone, Debug)]
pub struct MultiDistillReport {
    pub steps: usize,
    pub seconds: f64,
    /// (teacher name, held-out loss before, held-out loss after)
    pub per_teacher: Vec<(String, f64, f64)>,
    pub conflicts_dropped: usize,
}

/// Dedup/conflict handling for teacher records at the string level:
/// identical prompts with conflicting answers keep the majority answer
/// (ties: first teacher in registry order wins); dropped conflicts are
/// counted so a disagreeing teacher is visible, not silently averaged.
pub fn dedup_teacher_records(
    records: Vec<(String, String, String)>, // (teacher, prompt, answer)
) -> (Vec<(String, String, String)>, usize) {
    use std::collections::HashMap;
    let mut by_prompt: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (teacher, prompt, answer) in records {
        if !by_prompt.contains_key(&prompt) {
            order.push(prompt.clone());
        }
        by_prompt.entry(prompt).or_default().push((teacher, answer));
    }
    let mut kept = Vec::new();
    let mut dropped = 0usize;
    for prompt in order {
        let group = by_prompt.remove(&prompt).unwrap();
        // Majority answer; tie-break by first occurrence.
        let mut counts: Vec<(String, usize)> = Vec::new();
        for (_, ans) in &group {
            if let Some(c) = counts.iter_mut().find(|(a, _)| a == ans) {
                c.1 += 1;
            } else {
                counts.push((ans.clone(), 1));
            }
        }
        let best = counts.iter().max_by_key(|c| c.1).unwrap().0.clone();
        for (teacher, ans) in group {
            if ans == best {
                kept.push((teacher, prompt.clone(), ans));
            } else {
                dropped += 1;
            }
        }
    }
    (kept, dropped)
}

/// Multi-teacher distillation: weighted mixed CE+KL over N teachers.
/// Sampling weight per teacher is realized by pool replication
/// proportional to weight (capped), per-teacher held-out loss is tracked
/// before/after so a bad teacher is visible in the report.
pub fn train_multi_distill(
    model: &mut KeimModel,
    teachers: &[TeacherSpec],
    kl_weight: f32,
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    log_every: usize,
) -> MultiDistillReport {
    let before: Vec<(String, f64)> = teachers
        .iter()
        .map(|t| {
            let (l, _) = if t.heldout.is_empty() {
                (f64::NAN, 0)
            } else {
                eval_loss_fast(model, &t.heldout)
            };
            (t.name.clone(), l)
        })
        .collect();
    let max_w = teachers
        .iter()
        .map(|t| t.weight)
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let mut pool: Vec<(Example, SoftTargets)> = Vec::new();
    for t in teachers {
        let reps = ((t.weight / max_w) * 8.0).round().clamp(1.0, 8.0) as usize;
        for _ in 0..reps {
            pool.extend(t.records.iter().cloned());
        }
    }
    let rep = train_distill(model, &pool, kl_weight, steps, batch, lr, seed, log_every);
    let per_teacher = teachers
        .iter()
        .zip(before.iter())
        .map(|(t, (_, b))| {
            let (a, _) = if t.heldout.is_empty() {
                (f64::NAN, 0)
            } else {
                eval_loss_fast(model, &t.heldout)
            };
            (t.name.clone(), *b, a)
        })
        .collect();
    MultiDistillReport {
        steps: rep.steps,
        seconds: rep.seconds,
        per_teacher,
        conflicts_dropped: 0,
    }
}

/// Mean held-out loss (nats/token) over masked positions, inference path only
/// for state stepping but loss computed from logits (no training materialize).
pub fn eval_loss(model: &KeimModel, examples: &[Example]) -> (f64, usize) {
    let mut loss = 0.0f64;
    let mut tokens = 0usize;
    for ex in examples {
        let mut st = model.new_state(ex.role);
        for t in 0..ex.tokens.len().saturating_sub(1) {
            let logits = model.step(&mut st, ex.tokens[t] as usize);
            if ex.mask.get(t + 1).copied().unwrap_or(false) {
                let max = logits.iter().cloned().fold(f32::MIN, f32::max);
                let sum: f64 = logits.iter().map(|v| (*v - max).exp() as f64).sum();
                let p = ((logits[ex.tokens[t + 1] as usize] - max).exp() as f64 / sum).max(1e-12);
                loss += -p.ln();
                tokens += 1;
            }
        }
    }
    (
        if tokens > 0 {
            loss / tokens as f64
        } else {
            f64::NAN
        },
        tokens,
    )
}

/// Greedy BPE generation after prompt; stops at newline or max_tokens.
/// Constrained decoding: only tokens decoding to printable ASCII / newline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiteralProgress {
    Complete,
    Partial,
}

fn consume_json_literal(
    bytes: &[u8],
    position: &mut usize,
    expected: &[u8],
) -> Result<LiteralProgress, ()> {
    let remaining = &bytes[*position..];
    let compared = remaining.len().min(expected.len());
    if remaining[..compared] != expected[..compared] {
        return Err(());
    }
    if remaining.len() < expected.len() {
        *position = bytes.len();
        Ok(LiteralProgress::Partial)
    } else {
        *position += expected.len();
        Ok(LiteralProgress::Complete)
    }
}

fn parse_json_string_content(bytes: &[u8], start: usize) -> Result<Option<usize>, ()> {
    let mut position = start;
    let mut has_content = false;
    while let Some(byte) = bytes.get(position).copied() {
        match byte {
            b'"' => {
                return if has_content {
                    Ok(Some(position + 1))
                } else {
                    Err(())
                };
            }
            b'\\' => {
                let Some(escape) = bytes.get(position + 1).copied() else {
                    return Ok(None);
                };
                match escape {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        has_content = true;
                        position += 2;
                    }
                    b'u' => {
                        let available = bytes.len().saturating_sub(position + 2).min(4);
                        if !bytes[position + 2..position + 2 + available]
                            .iter()
                            .all(u8::is_ascii_hexdigit)
                        {
                            return Err(());
                        }
                        if available < 4 {
                            return Ok(None);
                        }
                        has_content = true;
                        position += 6;
                    }
                    _ => return Err(()),
                }
            }
            0..=31 => return Err(()),
            _ => {
                has_content = true;
                position += 1;
            }
        }
    }
    Ok(None)
}

fn tool_json_direct_prefix(bytes: &[u8], start: usize) -> bool {
    for field in [b",\"path\":\"".as_slice(), b",\"query\":\"".as_slice()] {
        let mut position = start;
        match consume_json_literal(bytes, &mut position, field) {
            Ok(LiteralProgress::Partial) => return true,
            Err(()) => continue,
            Ok(LiteralProgress::Complete) => {}
        }
        let Ok(Some(end)) = parse_json_string_content(bytes, position) else {
            return parse_json_string_content(bytes, position).is_ok();
        };
        position = end;
        return position == bytes.len()
            || (bytes.get(position) == Some(&b'}') && position + 1 == bytes.len());
    }
    false
}

fn tool_json_args_prefix(bytes: &[u8], start: usize) -> bool {
    let mut position = start;
    match consume_json_literal(bytes, &mut position, b",\"args\":{") {
        Ok(LiteralProgress::Partial) => return true,
        Err(()) => return false,
        Ok(LiteralProgress::Complete) => {}
    }
    if position == bytes.len() {
        return true;
    }
    loop {
        if bytes.get(position) != Some(&b'"') {
            return false;
        }
        position += 1;
        let Ok(Some(after_key)) = parse_json_string_content(bytes, position) else {
            return parse_json_string_content(bytes, position).is_ok();
        };
        position = after_key;
        match consume_json_literal(bytes, &mut position, b":\"") {
            Ok(LiteralProgress::Partial) => return true,
            Err(()) => return false,
            Ok(LiteralProgress::Complete) => {}
        }
        let Ok(Some(after_value)) = parse_json_string_content(bytes, position) else {
            return parse_json_string_content(bytes, position).is_ok();
        };
        position = after_value;
        match bytes.get(position) {
            None => return true,
            Some(b',') => {
                position += 1;
                if position == bytes.len() {
                    return true;
                }
            }
            Some(b'}') => {
                position += 1;
                return position == bytes.len()
                    || (bytes.get(position) == Some(&b'}') && position + 1 == bytes.len());
            }
            _ => return false,
        }
    }
}

/// Accepts supported path/query and nested-args tool-call JSON prefixes.
fn tool_json_prefix_valid(text: &str) -> bool {
    let bytes = text.as_bytes();
    if !bytes.iter().all(|byte| (b' '..=b'~').contains(byte)) {
        return false;
    }
    let mut position = 0;
    match consume_json_literal(bytes, &mut position, b"{\"tool\":\"") {
        Ok(LiteralProgress::Partial) => return true,
        Err(()) => return false,
        Ok(LiteralProgress::Complete) => {}
    }
    let Ok(Some(after_tool)) = parse_json_string_content(bytes, position) else {
        return parse_json_string_content(bytes, position).is_ok();
    };
    tool_json_direct_prefix(bytes, after_tool) || tool_json_args_prefix(bytes, after_tool)
}

fn tool_json_complete(text: &str) -> bool {
    if !tool_json_prefix_valid(text) {
        return false;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return false;
    };
    let Some(object) = value.as_object() else {
        return false;
    };
    let Some(tool) = object.get("tool").and_then(|tool| tool.as_str()) else {
        return false;
    };
    if object.len() != 2 || tool.is_empty() {
        return false;
    }
    if let Some(args) = object.get("args").and_then(|args| args.as_object()) {
        !args.is_empty()
            && args
                .values()
                .all(|value| value.as_str().is_some_and(|text| !text.is_empty()))
    } else {
        ["path", "query"].iter().any(|key| {
            object
                .get(*key)
                .and_then(|value| value.as_str())
                .is_some_and(|text| !text.is_empty())
        })
    }
}

fn generation_token_bytes(model: &KeimModel, token_id: usize) -> Option<Vec<u8>> {
    let tokenizer = model.tokenizer.as_ref()?;
    let vocab_len = tokenizer.vocabulary().len();
    if token_id == 0 {
        return None;
    }
    if token_id < vocab_len {
        return Some(tokenizer.vocabulary()[token_id].as_bytes().to_vec());
    }
    let byte = token_id.checked_sub(vocab_len)?;
    model
        .common_output_byte_is_available(byte)
        .then_some(vec![byte as u8])
}

fn generated_text_piece_is_allowed(piece: &str) -> bool {
    piece.chars().all(|character| {
        character == '\n'
            || (' '..='~').contains(&character)
            || (!character.is_ascii() && !character.is_control())
    })
}

/// Preview a native BPE piece or one virtual byte without exposing invalid
/// intermediate UTF-8 to the returned string or streaming callback.
fn preview_generated_token(
    model: &KeimModel,
    token_id: usize,
    pending_bytes: &[u8],
) -> Option<(String, Vec<u8>)> {
    let token_bytes = generation_token_bytes(model, token_id)?;
    let vocab_len = model.tokenizer.as_ref()?.vocabulary().len();
    let is_byte_fallback = token_id >= vocab_len;
    if pending_bytes.is_empty() && !is_byte_fallback {
        let piece = std::str::from_utf8(&token_bytes).ok()?;
        if !piece
            .chars()
            .all(|character| character == '\n' || (' '..='~').contains(&character))
        {
            return None;
        }
        return Some((piece.to_string(), Vec::new()));
    }
    if (is_byte_fallback && token_bytes.len() != 1)
        || (!pending_bytes.is_empty() && !is_byte_fallback)
    {
        return None;
    }
    let mut combined = pending_bytes.to_vec();
    combined.extend_from_slice(&token_bytes);
    match std::str::from_utf8(&combined) {
        Ok(piece) if generated_text_piece_is_allowed(piece) => {
            Some((piece.to_string(), Vec::new()))
        }
        Ok(_) => None,
        Err(error) if error.error_len().is_none() && error.valid_up_to() == 0 => {
            Some((String::new(), combined))
        }
        Err(_) => None,
    }
}

pub fn generate(model: &KeimModel, role: usize, prompt: &str, max_tokens: usize) -> String {
    let mut st = model.new_state(role);
    let mut logits = match step_generation_prompt(model, &mut st, prompt) {
        Ok(logits) => logits,
        Err(_) => return String::new(),
    };
    let mut out = String::new();
    let mut pending_bytes = Vec::new();
    for _ in 0..max_tokens {
        let next = logits
            .iter()
            .enumerate()
            .filter_map(|(token_id, &logit)| {
                let (piece, next_pending) =
                    preview_generated_token(model, token_id, &pending_bytes)?;
                if role == ROLE_TOOL {
                    if !next_pending.is_empty() {
                        return None;
                    }
                    let mut candidate = out.clone();
                    candidate.push_str(&piece);
                    if !tool_json_prefix_valid(&candidate) {
                        return None;
                    }
                }
                Some((token_id, logit))
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|(token_id, _)| token_id)
            .unwrap_or(0);
        if next == 0 {
            break;
        }
        let Some(token_bytes) = generation_token_bytes(model, next) else {
            break;
        };
        let Some((piece, next_pending)) = preview_generated_token(model, next, &pending_bytes)
        else {
            break;
        };
        if let Some(pos) = piece.find('\n') {
            out.push_str(&piece[..pos]);
            break;
        }
        out.push_str(&piece);
        pending_bytes = next_pending;
        if role == ROLE_TOOL && tool_json_complete(&out) {
            break;
        }
        logits = match step_generated_token(model, &mut st, next, &token_bytes) {
            Ok(logits) => logits,
            Err(_) => break,
        };
    }
    if role == ROLE_TOOL && !tool_json_complete(&out) {
        String::new()
    } else {
        out
    }
}

fn step_generation_prompt(
    model: &KeimModel,
    state: &mut KeimState,
    prompt: &str,
) -> Result<Vec<f32>, String> {
    if model.common_input_encoder.is_some() {
        let (logits, hidden) = model.step_common_input_with_hidden(
            state,
            &UniversalInputToken::TextBytes(prompt.as_bytes().to_vec()),
        )?;
        return Ok(model.generation_logits_with_byte_fallback(logits, &hidden));
    }
    let tokenizer = model
        .tokenizer
        .as_ref()
        .ok_or_else(|| "keimkern model needs BPE tokenizer".to_string())?;
    // Preserve direct legacy callers. Production app/API loaders migrate the
    // checkpoint before generation and take the common-input branch above.
    let ids = tokenizer.encode(prompt);
    let mut logits = Vec::new();
    for token in ids {
        logits = model.step(state, token);
    }
    Ok(logits)
}

fn step_generated_token(
    model: &KeimModel,
    state: &mut KeimState,
    token_id: usize,
    token_bytes: &[u8],
) -> Result<Vec<f32>, String> {
    if model.common_input_encoder.is_some() {
        let (logits, hidden) = model.step_common_input_with_hidden(
            state,
            &UniversalInputToken::TextBytes(token_bytes.to_vec()),
        )?;
        return Ok(model.generation_logits_with_byte_fallback(logits, &hidden));
    }
    if token_id >= model.cfg.vocab {
        return Err("byte fallback generation requires the common input encoder".into());
    }
    Ok(model.step(state, token_id))
}

/// Sampling controls for conversation/coding inference.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,        // 0 = greedy
    pub top_k: usize,            // 0 = off
    pub top_p: f32,              // 1.0 = off
    pub repetition_penalty: f32, // 1.0 = off
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub seed: u64,
}
impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.1,
            max_tokens: 128,
            stop: vec!["\n".into()],
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StreamReport {
    pub text: String,
    pub tokens: usize,
    pub seconds: f64,
    pub tok_per_sec: f64,
    pub state_bytes: usize,
    pub stopped_by: String,
}

/// Streaming generation with persistent per-agent Chimera state: pass the
/// same `state` across turns and the matrix fast-state/conv/ROSA history
/// carry over (constant bytes, no KV growth). `role: Some(r)` re-conditions
/// the hypernetwork role latent without resetting state. Callback receives
/// each decoded piece; return false to stop. Prompt tokens are stepped
/// through the state before generation (they also persist). Tool-role output
/// is constrained to a complete JSON object and emitted atomically.
pub fn generate_streaming<F: FnMut(&str) -> bool>(
    model: &KeimModel,
    state: &mut KeimState,
    role: Option<usize>,
    prompt: &str,
    params: &SamplingParams,
    mut on_piece: F,
) -> StreamReport {
    let start = std::time::Instant::now();
    if let Some(r) = role {
        state.cond = model.conditioning(r);
        state.alpha_gates = model.alpha_gates(r);
    }
    let mut logits = match step_generation_prompt(model, state, prompt) {
        Ok(logits) => logits,
        Err(error) => {
            return StreamReport {
                text: String::new(),
                tokens: 0,
                seconds: start.elapsed().as_secs_f64(),
                tok_per_sec: 0.0,
                state_bytes: model.state_bytes_per_agent(),
                stopped_by: format!("invalid_prompt:{error}"),
            };
        }
    };
    let mut rng = Rng::new(params.seed);
    let mut history: Vec<usize> = Vec::new();
    let mut text = String::new();
    let mut pending_bytes = Vec::new();
    let mut stopped_by = "max_tokens".to_string();
    let mut produced_tokens = 0usize;
    loop {
        if params.max_tokens > 0 && produced_tokens >= params.max_tokens {
            break;
        }
        // Candidate set: printable text and trained UTF-8 bytes; tools remain
        // constrained to complete ASCII JSON prefixes.
        let mut cand: Vec<(usize, f32)> = Vec::new();
        for (i, &logit) in logits.iter().enumerate() {
            let Some((piece, next_pending)) = preview_generated_token(model, i, &pending_bytes)
            else {
                continue;
            };
            if role == Some(ROLE_TOOL) {
                if !next_pending.is_empty() {
                    continue;
                }
                let mut candidate = text.clone();
                candidate.push_str(&piece);
                if !tool_json_prefix_valid(&candidate) {
                    continue;
                }
            }
            let mut adjusted_logit = logit;
            if params.repetition_penalty != 1.0 && history.contains(&i) {
                adjusted_logit = if adjusted_logit > 0.0 {
                    adjusted_logit / params.repetition_penalty
                } else {
                    adjusted_logit * params.repetition_penalty
                };
            }
            cand.push((i, adjusted_logit));
        }
        if cand.is_empty() {
            stopped_by = "no_candidates".into();
            break;
        }
        cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        if params.top_k > 0 {
            cand.truncate(params.top_k);
        }
        let next = if params.temperature <= 0.0 {
            cand[0].0
        } else {
            let max = cand[0].1;
            let mut probs: Vec<f64> = cand
                .iter()
                .map(|(_, l)| (((l - max) / params.temperature) as f64).exp())
                .collect();
            let sum: f64 = probs.iter().sum();
            for p in probs.iter_mut() {
                *p /= sum;
            }
            if params.top_p < 1.0 {
                let mut cum = 0.0;
                let mut keep = probs.len();
                for (i, p) in probs.iter().enumerate() {
                    cum += p;
                    if cum >= params.top_p as f64 {
                        keep = i + 1;
                        break;
                    }
                }
                cand.truncate(keep);
                probs.truncate(keep);
                let s: f64 = probs.iter().sum();
                for p in probs.iter_mut() {
                    *p /= s;
                }
            }
            let mut r = (rng.next_u64() % 1_000_000) as f64 / 1_000_000.0;
            let mut pick = cand[0].0;
            for (i, p) in probs.iter().enumerate() {
                if r < *p {
                    pick = cand[i].0;
                    break;
                }
                r -= p;
            }
            pick
        };
        let Some(token_bytes) = generation_token_bytes(model, next) else {
            stopped_by = "no_candidates".into();
            break;
        };
        let Some((piece, next_pending)) = preview_generated_token(model, next, &pending_bytes)
        else {
            stopped_by = "invalid_generated_piece:utf8".into();
            break;
        };
        pending_bytes = next_pending;
        history.push(next);
        produced_tokens = produced_tokens.saturating_add(1);
        text.push_str(&piece);
        if role == Some(ROLE_TOOL) {
            if tool_json_complete(&text) {
                if !on_piece(&text) {
                    stopped_by = "callback".into();
                } else {
                    stopped_by = "grammar_complete".into();
                }
                break;
            }
        } else {
            if let Some(stop) = params
                .stop
                .iter()
                .find(|s| !s.is_empty() && text.ends_with(s.as_str()))
            {
                text.truncate(text.len() - stop.len());
                stopped_by = format!("stop:{stop:?}");
                break;
            }
            if !piece.is_empty() && !on_piece(&piece) {
                stopped_by = "callback".into();
                break;
            }
        }
        logits = match step_generated_token(model, state, next, &token_bytes) {
            Ok(logits) => logits,
            Err(error) => {
                stopped_by = format!("invalid_generated_piece:{error}");
                break;
            }
        };
    }
    if role == Some(ROLE_TOOL) && !tool_json_complete(&text) {
        text.clear();
        stopped_by = "incomplete_tool_json".into();
    }
    let seconds = start.elapsed().as_secs_f64();
    StreamReport {
        tokens: history.len(),
        tok_per_sec: if seconds > 0.0 {
            history.len() as f64 / seconds
        } else {
            0.0
        },
        text,
        seconds,
        state_bytes: model.state_bytes_per_agent(),
        stopped_by,
    }
}

// --------------------------------------------------------------------- data
// Procedurally generated task data (labeled as such; not real-world corpus).
// Train and held-out use disjoint name/city/color/path pools and disjoint RNG
// seeds, so held-out success requires copying/computing unseen combinations.
pub const MAX_LOOPS: usize = 8;
pub const ROLE_CHAT: usize = 0;
pub const ROLE_CODE: usize = 1;
pub const ROLE_TOOL: usize = 2;
pub const ROLE_TEXT: usize = 3;

#[derive(Clone)]
pub struct Task {
    pub family: &'static str,
    pub prompt: String,
    pub answer: String,
    pub role: usize,
}
impl Task {
    pub fn example(&self, tok: &BpeTokenizer) -> Example {
        // Encode prompt and answer separately so answer-token masking is exact
        // even where a BPE merge would cross the prompt/answer boundary.
        let prompt_tokens = tok.encode(&self.prompt);
        let answer_tokens = tok.encode(&format!(
            "{}
",
            self.answer
        ));
        let mut tokens: Vec<u32> = prompt_tokens.iter().map(|&t| t as u32).collect();
        let mut mask = vec![false; tokens.len()];
        for t in answer_tokens {
            tokens.push(t as u32);
            mask.push(true);
        }
        Example {
            tokens,
            mask,
            role: self.role,
            common_input_rows: None,
        }
    }
}

const TRAIN_NAMES: &[&str] = &[
    "Ada", "Ben", "Cora", "Dev", "Elif", "Finn", "Gia", "Hugo", "Ines", "Jonas", "Kira", "Liam",
    "Mina", "Noah", "Ola", "Piotr",
];
const HELD_NAMES: &[&str] = &[
    "Quinn", "Rhea", "Sven", "Tara", "Umar", "Vera", "Wren", "Yusuf", "Zelda", "Amos", "Bree",
    "Cato",
];
const TRAIN_CITIES: &[&str] = &[
    "Paris", "Oslo", "Lima", "Cairo", "Perth", "Kyoto", "Berlin", "Austin", "Nairobi", "Lisbon",
    "Toronto", "Hanoi",
];
const HELD_CITIES: &[&str] = &[
    "Reykjavik",
    "Quito",
    "Gdansk",
    "Hobart",
    "Izmir",
    "Juneau",
    "Kigali",
    "Lublin",
    "Mostar",
    "Nantes",
];
const TRAIN_COLORS: &[&str] = &[
    "red", "blue", "green", "amber", "violet", "teal", "coral", "ivory",
];
const HELD_COLORS: &[&str] = &[
    "magenta",
    "ochre",
    "slate",
    "turquoise",
    "burgundy",
    "chartreuse",
];
const TRAIN_FILES: &[&str] = &[
    "main.rs",
    "lib.rs",
    "notes.md",
    "data.json",
    "app.py",
    "index.html",
    "config.toml",
    "test.rs",
];
const HELD_FILES: &[&str] = &[
    "parser.rs",
    "schema.sql",
    "README.md",
    "worker.py",
    "styles.css",
    "deploy.yaml",
    "model.rs",
];

fn synth_word(rng: &mut Rng, capital: bool) -> String {
    const ON: &[&str] = &[
        "ba", "cor", "da", "el", "far", "gal", "ha", "il", "jor", "ka", "lim", "mor", "na", "or",
        "pel", "quil", "ra", "sol", "ta", "ur", "vel", "wa", "ya", "zor", "bren", "cal", "dor",
        "est", "fal", "gor", "hel", "is", "kel", "lor", "mel", "nor", "ost", "per", "rin", "sel",
        "tor", "val",
    ];
    const END: &[&str] = &[
        "a", "an", "en", "ia", "in", "on", "or", "us", "ek", "ik", "ov", "ar", "er", "il", "um",
        "et",
    ];
    let mut w = format!("{}{}", rng.pick(ON), rng.pick(END));
    if rng.below(3) == 0 {
        w = format!("{}{}", w, rng.pick(END));
    }
    if capital {
        w[..1].to_uppercase() + &w[1..]
    } else {
        w
    }
}

fn gen_task(rng: &mut Rng, heldout: bool) -> Task {
    let colors = if heldout { HELD_COLORS } else { TRAIN_COLORS };
    // Train entities are freshly synthesized per example (copying is the only
    // strategy that works); held-out entities come from disjoint fixed pools.
    let name_owned;
    let city_owned;
    let file_owned;
    let name: &str = if heldout {
        rng.pick(HELD_NAMES)
    } else {
        name_owned = synth_word(rng, true);
        &name_owned
    };
    let city: &str = if heldout {
        rng.pick(HELD_CITIES)
    } else {
        city_owned = synth_word(rng, true);
        &city_owned
    };
    let file: &str = if heldout {
        rng.pick(HELD_FILES)
    } else {
        file_owned = format!(
            "{}.{}",
            synth_word(rng, false),
            rng.pick(&["rs", "md", "json", "py", "html", "toml", "css", "yaml", "sql"])
        );
        &file_owned
    };
    let _ = (TRAIN_NAMES, TRAIN_CITIES, TRAIN_FILES);
    match rng.below(10) {
        0 => {
            // In-context recall: facts in prompt, question selects one.
            let color = rng.pick(colors);
            let age = rng.range(18, 80);
            let (q, a) = match rng.below(4) {
                0 => ("What city?", city.to_string()),
                1 => ("What color?", color.to_string()),
                2 => ("What name?", name.to_string()),
                _ => ("What age?", age.to_string()),
            };
            Task {
                family: "recall",
                prompt: format!("Name: {name}. City: {city}. Color: {color}. Age: {age}.\nQ: {q}\nA: "),
                answer: a,
                role: ROLE_CHAT,
            }
        }
        1 => {
            // Curriculum mix: small (learn the operation), full range,
            // two-step, and missing-operand variants.
            match rng.below(6) {
                0 => { let a = rng.range(2, 20); let b = rng.range(2, 20);
                    Task { family: "arithmetic", prompt: format!("Q: {a}+{b}=\nA: "), answer: (a+b).to_string(), role: ROLE_CHAT } }
                1 => { let a = rng.range(3, 98); let b = rng.range(3, 98);
                    Task { family: "arithmetic", prompt: format!("Q: {a}+{b}=\nA: "), answer: (a+b).to_string(), role: ROLE_CHAT } }
                2 => { let a = rng.range(10, 99); let b = rng.range(2, a - 1);
                    Task { family: "arithmetic", prompt: format!("Q: {a}-{b}=\nA: "), answer: (a-b).to_string(), role: ROLE_CHAT } }
                3 => { let a = rng.range(3, 19); let b = rng.range(3, 12);
                    Task { family: "arithmetic", prompt: format!("Q: {a}*{b}=\nA: "), answer: (a*b).to_string(), role: ROLE_CHAT } }
                4 => { let a = rng.range(2, 30); let b = rng.range(2, 30); let c = rng.range(2, 9);
                    Task { family: "arithmetic", prompt: format!("Q: ({a}+{b})*{c}=\nA: "), answer: ((a+b)*c).to_string(), role: ROLE_CHAT } }
                _ => { let a = rng.range(3, 60); let b = rng.range(3, 60);
                    Task { family: "arithmetic", prompt: format!("Q: {a}+?={}\nA: ", a+b), answer: b.to_string(), role: ROLE_CHAT } }
            }
        }
        2 => {
            // Code patch: buggy Rust line -> correct replacement line.
            let f = rng.pick(&["calc", "compute", "eval", "solve", "apply", "derive"]);
            let (buggy, correct, test) = match rng.below(6) {
                0 => { let k = rng.range(2, 40); (format!("    a - {k}"), format!("    a + {k}"), format!("assert_eq!({f}(10), {});", 10 + k)) }
                1 => { let k = rng.range(2, 12); (format!("    a + {k}"), format!("    a * {k}"), format!("assert_eq!({f}(7), {});", 7 * k)) }
                2 => ("    if a < b { a } else { b }".into(), "    if a > b { a } else { b }".into(), format!("assert_eq!({f}(3, 9), 9);")),
                3 => ("    if a > b { a } else { b }".into(), "    if a < b { a } else { b }".into(), format!("assert_eq!({f}(3, 9), 3);")),
                4 => ("    a * a + 1".into(), "    a * a".into(), format!("assert_eq!({f}(5), 25);")),
                _ => ("    a % 2 == 1".into(), "    a % 2 == 0".into(), format!("assert!({f}(8));")),
            };
            let sig = if correct.contains('b') && !correct.contains("a *") && !correct.contains("a +") && !correct.contains("a -") && !correct.contains("a %") {
                format!("fn {f}(a: i64, b: i64) -> i64 {{")
            } else if correct.contains("==") {
                format!("fn {f}(a: i64) -> bool {{")
            } else {
                format!("fn {f}(a: i64) -> i64 {{")
            };
            Task {
                family: "code_patch",
                prompt: format!(
                    "Fix the bug. Reply with the corrected line only.\n{sig}\n{buggy}\n}}\nTest: {test}\nPatch:"
                ),
                answer: correct,
                role: ROLE_CODE,
            }
        }
        3 => {
            match rng.below(4) {
                0 => { let (verb, tool) = *rng.pick(&[("read", "read_file"), ("delete", "delete_file"), ("open", "read_file")]);
                    Task { family: "tool_call", prompt: format!("User: {verb} {file}\nTool: "),
                        answer: format!("{{\"tool\":\"{tool}\",\"path\":\"{file}\"}}"), role: ROLE_TOOL } }
                1 => { let q = synth_word(rng, false);
                    Task { family: "tool_call", prompt: format!("Tools: search(query), read_file(path).\nUser: search for {q}\nTool: "),
                        answer: format!("{{\"tool\":\"search\",\"query\":\"{q}\"}}"), role: ROLE_TOOL } }
                2 => { let dir = synth_word(rng, false);
                    Task { family: "tool_call", prompt: format!("Tools: list_dir(path), delete_file(path).\nUser: list {dir}\nTool: "),
                        answer: format!("{{\"tool\":\"list_dir\",\"path\":\"{dir}\"}}"), role: ROLE_TOOL } }
                _ => Task { family: "tool_call", prompt: format!("Tools: run_tests(path), read_file(path).\nUser: run tests in {file}\nTool: "),
                        answer: format!("{{\"tool\":\"run_tests\",\"path\":\"{file}\"}}"), role: ROLE_TOOL },
            }
        }
        4 => {
            match rng.below(3) {
                0 => Task { family: "conversation", prompt: format!("User: Hi, I am {name} from {city}.\nAssistant: Hello {name} from {city}. How can I help?\nUser: What is my name?\nAssistant: "), answer: format!("Your name is {name}."), role: ROLE_CHAT },
                1 => Task { family: "conversation", prompt: format!("User: Hi, I am {name} from {city}.\nAssistant: Hello {name} from {city}. How can I help?\nUser: Where am I from?\nAssistant: "), answer: format!("You are from {city}."), role: ROLE_CHAT },
                _ => Task { family: "conversation", prompt: "User: What can you do?\nAssistant: ".into(), answer: "I can chat, do arithmetic, call tools, and patch code.".into(), role: ROLE_CHAT },
            }
        }
        6 => {
            let word = if heldout { rng.pick(HELD_NAMES).to_string() } else { synth_word(rng, true) };
            let code = rng.range(100, 999);
            match rng.below(4) {
                0 => Task { family: "copy", prompt: format!("Copy exactly: {word}-{code}\nA: "), answer: format!("{word}-{code}"), role: ROLE_CHAT },
                1 => { let w2 = synth_word(rng, false);
                    Task { family: "copy", prompt: format!("Copy exactly: {w2}_{code}\nA: "), answer: format!("{w2}_{code}"), role: ROLE_CHAT } }
                2 => Task { family: "copy", prompt: format!("Copy exactly: {file}\nA: "), answer: file.to_string(), role: ROLE_CHAT },
                _ => { let d = rng.range(10000, 99999);
                    Task { family: "copy", prompt: format!("Copy exactly: {d}\nA: "), answer: d.to_string(), role: ROLE_CHAT } }
            }
        }
        7 => {
            // Instruction following: format constraints on a known answer.
            match rng.below(4) {
                0 => Task { family: "instruction", prompt: format!("Reply with only the city name. {name} lives in {city}. Where does {name} live?\nA: "), answer: city.to_string(), role: ROLE_CHAT },
                1 => { let a = rng.range(2, 50); let b = rng.range(2, 50);
                    Task { family: "instruction", prompt: format!("Answer with only a number: {a} plus {b}?\nA: "), answer: (a+b).to_string(), role: ROLE_CHAT } }
                2 => Task { family: "instruction", prompt: format!("Reply in exactly this form: Name: <name>. The name is {name}.\nA: "), answer: format!("Name: {name}"), role: ROLE_CHAT },
                _ => { let color = rng.pick(colors);
                    Task { family: "instruction", prompt: format!("Say yes or no only. Is {color} a color?\nA: "), answer: "yes".into(), role: ROLE_CHAT } }
            }
        }
        8 => {
            // Multi-turn conversation with an update/correction.
            let city2_owned;
            let city2: &str = if heldout { rng.pick(HELD_CITIES) } else { city2_owned = synth_word(rng, true); &city2_owned };
            let color = rng.pick(colors);
            match rng.below(3) {
                0 => Task { family: "multiturn", prompt: format!("User: I am {name} and I live in {city}.\nAssistant: Noted.\nUser: I moved to {city2}.\nAssistant: Updated.\nUser: Where do I live now?\nAssistant: "), answer: format!("You live in {city2}."), role: ROLE_CHAT },
                1 => Task { family: "multiturn", prompt: format!("User: My favorite color is {color}.\nAssistant: Nice.\nUser: What is my favorite color?\nAssistant: "), answer: format!("Your favorite color is {color}."), role: ROLE_CHAT },
                _ => { let code = rng.range(100, 999);
                    Task { family: "multiturn", prompt: format!("User: Hi, I am {name}.\nAssistant: Hello {name}.\nUser: Please remember the code {code}.\nAssistant: Remembered.\nUser: What code did I give?\nAssistant: "), answer: format!("The code is {code}."), role: ROLE_CHAT } }
            }
        }
        9 => {
            // Longer code patch: more context lines, one corrected line.
            let f = rng.pick(&["calc", "compute", "eval", "solve", "apply", "derive"]);
            let k = rng.range(2, 30);
            let (buggy, correct, test) = match rng.below(4) {
                0 => (format!("    if a > {k} {{ {k} }} else {{ a }}"), format!("    if a < {k} {{ {k} }} else {{ a }}"), format!("assert_eq!({f}(1), {k});")),
                1 => (format!("    a * {k} + a"), format!("    a * {k}"), format!("assert_eq!({f}(3), {});", 3*k)),
                2 => ("    (a + b) / 2".to_string(), "    (a + b) * 2".to_string(), format!("assert_eq!({f}(3, 5), 16);")),
                _ => (format!("    a - {k}"), format!("    a + {k}"), format!("assert_eq!({f}(10), {});", 10+k)),
            };
            let sig = if correct.contains('b') { format!("fn {f}(a: i64, b: i64) -> i64 {{") } else { format!("fn {f}(a: i64) -> i64 {{") };
            Task { family: "code_patch",
                prompt: format!("Fix the bug. Reply with the corrected line only.\n// helper for {name}\n{sig}\n    let a = a;\n{buggy}\n}}\nTest: {test}\nPatch:"),
                answer: correct, role: ROLE_CODE }
        }
        _ => {
            // Sequence continuation: arithmetic progression / doubling.
            let start = rng.range(1, 30);
            let step = rng.range(2, 9);
            let seq: Vec<String> = (0..4).map(|i| (start + step * i).to_string()).collect();
            Task {
                family: "sequence",
                prompt: format!("Q: Next: {}, ?\nA: ", seq.join(", ")),
                answer: (start + step * 4).to_string(),
                role: ROLE_CHAT,
            }
        }
    }
}

pub fn gen_tasks(n: usize, heldout: bool, seed: u64) -> Vec<Task> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| gen_task(&mut rng, heldout)).collect()
}

/// The exact operation used by the GUI's "Upgrade checkpoint + train JEPA &
/// TTT-E2E" action. It uses the bounded deterministic synthetic training-task
/// pool (`heldout = false`), never reads bridge-only or comparison evaluation
/// data, verifies both parameter groups changed, and preserves the source file.
pub fn upgrade_checkpoint_and_train_joint(
    source_path: &str,
    output_path: &str,
) -> Result<(KeimModel, TrainReport, usize), String> {
    if std::path::Path::new(output_path).exists() {
        return Err(format!(
            "refusing to overwrite existing checkpoint {output_path}"
        ));
    }
    let legacy = load_checkpoint(source_path)
        .map_err(|error| format!("could not load checkpoint {source_path}: {error}"))?;
    let mut model = legacy.upgrade_for_chimera_training()?;
    let tokenizer = model.tokenizer.as_ref().ok_or_else(|| {
        "joint JEPA + TTT-E2E training needs a checkpoint with a BPE tokenizer".to_string()
    })?;
    let tasks = gen_tasks(8_000, false, 111);
    let pool: Vec<Example> = tasks.iter().map(|task| task.example(tokenizer)).collect();
    let jepa_offset = model
        .jepa_off
        .ok_or_else(|| "joint checkpoint upgrade did not create a JEPA predictor".to_string())?;
    let jepa_before = model.params[jepa_offset..].to_vec();
    let ttt_before = model.ttt_hidden_state.clone().ok_or_else(|| {
        "joint checkpoint upgrade did not create TTT-E2E Hidden State".to_string()
    })?;
    let report = train(&mut model, &pool, 300, 32, 4e-3, 42, 0);
    let jepa_changed = model.params[jepa_offset..]
        .iter()
        .zip(jepa_before.iter())
        .any(|(after, before)| (after - before).abs() > 1e-9);
    let ttt_changed = model.ttt_hidden_state.as_ref() != Some(&ttt_before);
    if report.tokens == 0
        || model.jepa_training_steps() == 0
        || model.ttt_e2e_training_steps() == 0
        || !jepa_changed
        || !ttt_changed
    {
        return Err(
            "joint training did not update both JEPA and TTT-E2E; source checkpoint left unchanged"
                .into(),
        );
    }
    model.enable_common_input_v1(32, 0.03)?;
    let bytes = save_checkpoint(&model, output_path)
        .map_err(|error| format!("joint training finished but save failed: {error}"))?;
    Ok((model, report, bytes))
}

/// Text examples: fixed-length BPE token chunks, loss on all positions.
pub fn text_examples(
    text: &str,
    tok: &BpeTokenizer,
    chunk: usize,
    max_chunks: usize,
) -> Vec<Example> {
    tok.encode(text)
        .chunks(chunk)
        .take(max_chunks)
        .filter(|c| c.len() > 16)
        .map(|c| Example {
            tokens: c.iter().map(|&t| t as u32).collect(),
            mask: vec![true; c.len()],
            role: ROLE_TEXT,
            common_input_rows: None,
        })
        .collect()
}

/// Train the BPE tokenizer on training text only (task prompts/answers +
/// repo text), reusing the existing tokenizer approach. Returns tokenizer
/// whose vocabulary length sets KeimConfig::vocab.
pub fn train_tokenizer(training_text: &str, vocab: usize) -> Result<BpeTokenizer, String> {
    let text: String = training_text.chars().take(500_000).collect();
    BpeTokenizer::train(&text, vocab, 2)
}

// --------------------------------------------------------------- checkpoint
// Checkpoint = config + seeds + BPE tokenizer (vocab/merges) + learned f32
// payload. Tokenizer bytes are part of checkpoint/disk bytes and reported
// separately from learned parameter bytes.
const MAGIC: &[u8; 8] = b"KEIMKRN2";
/// Alpha-hypernetwork checkpoints: same layout + alpha_hyper_rank u64
/// appended to the config header. Legacy KEIMKRN2 files load with rank 0.
const MAGIC3: &[u8; 8] = b"KEIMKRN3";
/// JEPA-enabled checkpoints: KEIMKRN4 header, predictor tensors appended to
/// the learned payload, followed by the number of optimizer steps applied.
const MAGIC4: &[u8; 8] = b"KEIMKRN4";
/// Joint JEPA + TTT-E2E checkpoints: KEIMKRN4 payload plus the persisted
/// TTT-E2E tensors, its configured inner-rate bound, and optimizer steps.
const MAGIC5: &[u8; 8] = b"KEIMKRN5";
/// Common byte/event input v1 with an explicitly versioned native-BPE readout.
const MAGIC6: &[u8; 8] = b"KEIMKRN6";
/// Common byte output generation v3 with a persisted mask of trained byte rows.
const MAGIC7: &[u8; 8] = b"KEIMKRN7";
/// Common byte output generation v4 with all 256 byte IDs available.
const MAGIC8: &[u8; 8] = b"KEIMKRN8";
const MAX_CHECKPOINT_BYTES: usize = 512 * 1024 * 1024;
const MAX_CHECKPOINT_PARAMETERS: usize = 64 * 1024 * 1024;
const MAX_CHECKPOINT_VOCAB: usize = 1_000_000;
const MAX_CHECKPOINT_DIMENSION: usize = 16_384;
const MAX_CHECKPOINT_LAYERS: usize = 256;

fn checked_checkpoint_model_parameters(
    cfg: &KeimConfig,
    with_jepa: bool,
    with_ttt_e2e: bool,
) -> Option<usize> {
    fn matrix_cost(cfg: &KeimConfig, rows: usize, cols: usize) -> Option<usize> {
        let weights = if cfg.dense {
            rows.checked_mul(cols)?
        } else {
            rows.checked_mul(cfg.basis_k)?
                .checked_add(rows.checked_mul(cfg.rank)?)?
                .checked_add(cols.checked_mul(cfg.rank)?)?
        };
        weights.checked_add(rows)
    }
    let mut total = 0usize;
    let mut add = |value: usize| -> Option<()> {
        total = total.checked_add(value)?;
        Some(())
    };
    // Three Q/K/V/gate components, router, and output head.
    for _ in 0..9 {
        add(matrix_cost(cfg, cfg.hidden, cfg.hidden)?)?;
    }
    for _ in 0..3 {
        add(matrix_cost(cfg, 2, cfg.hidden)?)?;
    }
    add(matrix_cost(cfg, SULORA_EXPERTS, cfg.hidden)?)?;
    add(matrix_cost(cfg, cfg.vocab, cfg.hidden)?)?;
    for value in [
        cfg.hidden.checked_mul(cfg.conv_width)?,
        cfg.hidden,
        ROSA_CHANNELS.checked_mul(ROSA_PATTERNS)?.checked_mul(ROSA_CODE_DIM)?,
        SULORA_EXPERTS.checked_mul(SULORA_DIM)?,
        5,
        cfg.vocab.checked_mul(cfg.emb_dim)?,
        cfg.hidden,
        cfg.roles.checked_mul(cfg.role_dim)?,
        cfg.role_dim.checked_mul(2)?.checked_mul(cfg.layers)?,
        2usize.checked_mul(cfg.layers)?,
        MAX_LOOPS.checked_mul(2)?.checked_mul(cfg.layers)?,
    ] {
        add(value)?;
    }
    if cfg.alpha_hyper_rank > 0 && !cfg.dense {
        let outputs = 2usize.checked_mul(ALPHA_SPECS)?.checked_mul(cfg.basis_k)?;
        add(cfg.role_dim.checked_mul(cfg.alpha_hyper_rank)?)?;
        add(cfg.alpha_hyper_rank)?;
        add(cfg.alpha_hyper_rank.checked_mul(outputs)?)?;
        add(outputs)?;
    }
    if with_jepa {
        add(jepa_parameter_count(cfg.hidden))?;
    }
    if with_ttt_e2e {
        let hidden_sq = cfg.hidden.checked_mul(cfg.hidden)?;
        add(hidden_sq.checked_mul(5)?.checked_add(cfg.hidden.checked_mul(7)?)?.checked_add(2)?)?;
    }
    Some(total)
}

fn validate_checkpoint_config(
    cfg: &KeimConfig,
    with_jepa: bool,
    with_ttt_e2e: bool,
) -> Result<(), &'static str> {
    if cfg.vocab == 0 || cfg.vocab > MAX_CHECKPOINT_VOCAB
        || cfg.hidden == 0 || cfg.hidden > MAX_CHECKPOINT_DIMENSION
        || cfg.layers == 0 || cfg.layers > MAX_CHECKPOINT_LAYERS
        || cfg.basis_k == 0 || cfg.basis_k > MAX_CHECKPOINT_DIMENSION
        || cfg.rank == 0 || cfg.rank > MAX_CHECKPOINT_DIMENSION
        || cfg.emb_dim == 0 || cfg.emb_dim > MAX_CHECKPOINT_DIMENSION
        || cfg.conv_width == 0 || cfg.conv_width > MAX_CHECKPOINT_DIMENSION
        || cfg.roles == 0 || cfg.roles > MAX_CHECKPOINT_DIMENSION
        || cfg.role_dim == 0 || cfg.role_dim > MAX_CHECKPOINT_DIMENSION
        || cfg.alpha_hyper_rank > MAX_CHECKPOINT_DIMENSION
        || cfg.loops == 0 || cfg.loops > MAX_LOOPS
        || cfg.heads == 0 || cfg.heads > cfg.hidden || cfg.hidden % cfg.heads != 0
    {
        return Err("checkpoint model dimensions are outside supported bounds");
    }
    let parameters = checked_checkpoint_model_parameters(cfg, with_jepa, with_ttt_e2e)
        .ok_or("checkpoint model parameter count overflows")?;
    if parameters > MAX_CHECKPOINT_PARAMETERS {
        return Err("checkpoint model exceeds the 64-million-parameter loading limit");
    }
    Ok(())
}
pub fn tokenizer_bytes(model: &KeimModel) -> usize {
    match &model.tokenizer {
        None => 0,
        Some(tok) => {
            24 + tok.vocabulary().iter().map(|t| 4 + t.len()).sum::<usize>()
                + tok.merges().len() * 8
        }
    }
}

fn atomic_checkpoint_write(path: &str, payload: &[u8]) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    use std::path::Path;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let destination = Path::new(path);
    let filename = destination
        .file_name()
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "checkpoint path has no filename"))?;
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let prefix = format!(".{}.online-", filename.to_string_lossy());
    let mut temp_path = None;
    let mut temp_file = None;
    for _ in 0..32 {
        let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!("{prefix}{}-{sequence}.tmp", std::process::id()));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                temp_path = Some(candidate);
                temp_file = Some(file);
                break;
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    let temp_path = temp_path.ok_or_else(|| {
        Error::new(
            ErrorKind::AlreadyExists,
            "could not allocate checkpoint temp file",
        )
    })?;
    let mut temp_file = temp_file.expect("temp path and file are allocated together");
    let staged = (|| -> std::io::Result<()> {
        temp_file.write_all(payload)?;
        temp_file.sync_all()?;
        drop(temp_file);
        validate_staged_payload(&temp_path, payload)?;
        atomic_replace_checkpoint(&temp_path, destination)?;
        #[cfg(unix)]
        if let Ok(directory) = std::fs::File::open(parent) {
            let _ = directory.sync_all();
        }
        cleanup_stale_checkpoint_temps(parent, &prefix);
        Ok(())
    })();
    if staged.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    staged
}

fn validate_staged_payload(path: &std::path::Path, payload: &[u8]) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Read};

    let mut file = std::fs::File::open(path)?;
    let mut buffer = [0u8; 64 * 1024];
    let mut offset = 0usize;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        let end = offset.saturating_add(read);
        if end > payload.len() || payload[offset..end] != buffer[..read] {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "staged checkpoint differs from serialized payload",
            ));
        }
        offset = end;
    }
    if offset != payload.len() {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            "staged checkpoint is shorter than serialized payload",
        ));
    }
    Ok(())
}

#[cfg(not(windows))]
fn atomic_replace_checkpoint(
    source: &std::path::Path,
    destination: &std::path::Path,
) -> std::io::Result<()> {
    std::fs::rename(source, destination)
}

#[cfg(windows)]
fn atomic_replace_checkpoint(
    source: &std::path::Path,
    destination: &std::path::Path,
) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let source_wide: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination_wide: Vec<u16> = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    let result = unsafe {
        MoveFileExW(
            source_wide.as_ptr(),
            destination_wide.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if result == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn cleanup_stale_checkpoint_temps(parent: &std::path::Path, prefix: &str) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let stale_after = std::time::Duration::from_secs(24 * 60 * 60);
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with(prefix) || !name.ends_with(".tmp") {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|metadata| metadata.modified())
            .ok()
            .and_then(|modified| now.duration_since(modified).ok())
            .is_some_and(|age| age >= stale_after);
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn serialize_checkpoint(model: &KeimModel) -> Vec<u8> {
    let cfg = &model.cfg;
    let mut buf = Vec::new();
    buf.extend_from_slice(if let Some(encoder) = &model.common_input_encoder {
        match encoder.output_representation_version {
            COMMON_OUTPUT_BYTE_GENERATION_VERSION => MAGIC7,
            COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION => MAGIC8,
            _ => MAGIC6,
        }
    } else if model.ttt_e2e_enabled() {
        MAGIC5
    } else if model.jepa_enabled() {
        MAGIC4
    } else if cfg.alpha_hyper_rank > 0 {
        MAGIC3
    } else {
        MAGIC
    });
    for v in [
        cfg.vocab as u64,
        cfg.hidden as u64,
        cfg.layers as u64,
        cfg.basis_k as u64,
        cfg.rank as u64,
        cfg.emb_dim as u64,
        cfg.conv_width as u64,
        cfg.roles as u64,
        cfg.role_dim as u64,
        cfg.seed,
        cfg.dense as u64,
        cfg.loops as u64,
        cfg.adaptive_halting as u64,
        cfg.heads as u64,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    if model.common_input_encoder.is_some() || model.jepa_enabled() || cfg.alpha_hyper_rank > 0 {
        buf.extend_from_slice(&(cfg.alpha_hyper_rank as u64).to_le_bytes());
    }
    if let Some(encoder) = &model.common_input_encoder {
        let flags = u64::from(model.jepa_enabled()) | (u64::from(model.ttt_e2e_enabled()) << 1);
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&encoder.version.to_le_bytes());
        buf.extend_from_slice(&encoder.output_representation_version.to_le_bytes());
    }
    match &model.tokenizer {
        None => buf.extend_from_slice(&0u64.to_le_bytes()),
        Some(tok) => {
            buf.extend_from_slice(&(tok.vocabulary().len() as u64).to_le_bytes());
            buf.extend_from_slice(&(tok.base_vocabulary_size() as u64).to_le_bytes());
            for token in tok.vocabulary() {
                buf.extend_from_slice(&(token.len() as u32).to_le_bytes());
                buf.extend_from_slice(token.as_bytes());
            }
            buf.extend_from_slice(&(tok.merges().len() as u64).to_le_bytes());
            for (a, b) in tok.merges() {
                buf.extend_from_slice(&(*a as u32).to_le_bytes());
                buf.extend_from_slice(&(*b as u32).to_le_bytes());
            }
        }
    }
    for p in &model.params {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    if model.jepa_enabled() {
        buf.extend_from_slice(&model.jepa_training_steps.to_le_bytes());
    }
    if let Some(ttt) = model.ttt_hidden_state.as_ref() {
        buf.extend_from_slice(&model.ttt_e2e_training_steps.to_le_bytes());
        buf.extend_from_slice(&(ttt.config.inner_learning_rate_micros as u64).to_le_bytes());
        for values in [
            &ttt.qkv_projection,
            &ttt.qkv_bias,
            &ttt.decay_projection,
            &ttt.decay_bias,
            &ttt.update_projection,
            &ttt.initial_state,
        ] {
            for value in values {
                buf.extend_from_slice(&value.to_le_bytes());
            }
        }
        buf.extend_from_slice(&ttt.update_bias.to_le_bytes());
        buf.extend_from_slice(&ttt.inner_learning_rate.to_le_bytes());
    }
    if let Some(encoder) = &model.common_input_encoder {
        buf.extend_from_slice(&(encoder.alignment_samples as u64).to_le_bytes());
        buf.extend_from_slice(&(encoder.trained_bytes as u64).to_le_bytes());
        buf.extend_from_slice(&(encoder.embeddings.len() as u64).to_le_bytes());
        for value in &encoder.embeddings {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        if encoder.output_representation_version == COMMON_OUTPUT_BYTE_GENERATION_VERSION {
            for chunk in encoder.output_trained_bytes.chunks(8) {
                let packed = chunk.iter().enumerate().fold(0u8, |bits, (bit, trained)| {
                    bits | (u8::from(*trained) << bit)
                });
                buf.push(packed);
            }
        }
    }
    buf
}

pub fn save_checkpoint(model: &KeimModel, path: &str) -> std::io::Result<usize> {
    let invalid = |message: &'static str| std::io::Error::new(std::io::ErrorKind::InvalidInput, message);
    validate_checkpoint_config(&model.cfg, model.jepa_enabled(), model.ttt_e2e_enabled())
        .map_err(invalid)?;
    if model.params.len() > MAX_CHECKPOINT_PARAMETERS
        || model.params.iter().any(|parameter| !parameter.is_finite())
    {
        return Err(invalid("model parameters exceed checkpoint bounds or contain non-finite values"));
    }
    if let Some(tokenizer) = &model.tokenizer {
        if tokenizer.vocabulary().is_empty()
            || tokenizer.vocabulary().len() > MAX_CHECKPOINT_VOCAB
            || tokenizer.base_vocabulary_size() == 0
            || tokenizer.base_vocabulary_size() > tokenizer.vocabulary().len()
            || tokenizer.merges().len() > MAX_CHECKPOINT_VOCAB.saturating_mul(16)
        {
            return Err(invalid("tokenizer exceeds checkpoint bounds"));
        }
    }
    let buf = serialize_checkpoint(model);
    if buf.len() > MAX_CHECKPOINT_BYTES {
        return Err(invalid("checkpoint exceeds the 512 MiB loading limit"));
    }
    atomic_checkpoint_write(path, &buf)?;
    Ok(buf.len())
}
pub fn load_checkpoint(path: &str) -> std::io::Result<KeimModel> {
    use std::io::Read as _;
    let mut buf = Vec::new();
    std::fs::File::open(path)?
        .take((MAX_CHECKPOINT_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    if buf.len() > MAX_CHECKPOINT_BYTES {
        return Err(bad("checkpoint exceeds the 512 MiB loading limit"));
    }
    let is_v3 = buf.len() >= 8 && &buf[..8] == MAGIC3;
    let is_v4 = buf.len() >= 8 && &buf[..8] == MAGIC4;
    let is_v5 = buf.len() >= 8 && &buf[..8] == MAGIC5;
    let is_v6 = buf.len() >= 8 && &buf[..8] == MAGIC6;
    let is_v7 = buf.len() >= 8 && &buf[..8] == MAGIC7;
    let is_v8 = buf.len() >= 8 && &buf[..8] == MAGIC8;
    let is_common = is_v6 || is_v7 || is_v8;
    let has_alpha_rank = is_v3 || is_v4 || is_v5 || is_common;
    if buf.len() < 8 + 112
        || (&buf[..8] != MAGIC && !is_v3 && !is_v4 && !is_v5 && !is_common)
        || (has_alpha_rank && buf.len() < 8 + 112 + 8)
    {
        return Err(bad("bad keimkern checkpoint"));
    }
    let get = |i: usize| u64::from_le_bytes(buf[8 + i * 8..16 + i * 8].try_into().unwrap());
    let common_header = if is_common {
        if buf.len() < 8 + 112 + 8 + 24 {
            return Err(bad("truncated common-input representation header"));
        }
        let flags = u64::from_le_bytes(buf[128..136].try_into().unwrap());
        let input_version = u64::from_le_bytes(buf[136..144].try_into().unwrap());
        let output_version = u64::from_le_bytes(buf[144..152].try_into().unwrap());
        let output_version_matches_magic = match (is_v6, is_v7, is_v8) {
            (true, false, false) => matches!(
                output_version,
                COMMON_OUTPUT_NATIVE_BPE_VERSION | COMMON_OUTPUT_BYTE_FALLBACK_VERSION
            ),
            (false, true, false) => output_version == COMMON_OUTPUT_BYTE_GENERATION_VERSION,
            (false, false, true) => {
                output_version == COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION
            }
            _ => false,
        };
        if flags & !3 != 0
            || input_version != COMMON_INPUT_V1_VERSION
            || !output_version_matches_magic
        {
            return Err(bad("unsupported common-input/output representation"));
        }
        Some((
            flags & 1 != 0,
            flags & 2 != 0,
            input_version,
            output_version,
        ))
    } else {
        None
    };
    let to_usize = |index: usize| -> std::io::Result<usize> {
        usize::try_from(get(index)).map_err(|_| bad("checkpoint dimension is out of range"))
    };
    if get(10) > 1 || get(12) > 1 {
        return Err(bad("checkpoint boolean config field is invalid"));
    }
    let cfg = KeimConfig {
        vocab: to_usize(0)?,
        hidden: to_usize(1)?,
        layers: to_usize(2)?,
        basis_k: to_usize(3)?,
        rank: to_usize(4)?,
        emb_dim: to_usize(5)?,
        conv_width: to_usize(6)?,
        roles: to_usize(7)?,
        role_dim: to_usize(8)?,
        seed: get(9),
        dense: get(10) == 1,
        loops: to_usize(11)?,
        random_loops: true,
        adaptive_halting: get(12) == 1,
        halt_threshold: 0.05,
        heads: to_usize(13)?,
        alpha_hyper_rank: if has_alpha_rank { to_usize(14)? } else { 0 },
    };
    let (with_jepa, with_ttt) = common_header
        .map(|(has_jepa, has_ttt, _, _)| (has_jepa, has_ttt))
        .unwrap_or((is_v4 || is_v5, is_v5));
    validate_checkpoint_config(&cfg, with_jepa, with_ttt).map_err(bad)?;
    let mut model = if let Some((has_jepa, has_ttt, _, _)) = common_header {
        KeimModel::new_with_components(cfg, has_jepa, has_ttt)
    } else if is_v5 {
        KeimModel::new_with_components(cfg, true, true)
    } else if is_v4 {
        KeimModel::new_with_components(cfg, true, false)
    } else {
        KeimModel::new_legacy(cfg)
    };
    let mut pos = 8 + 112 + if has_alpha_rank { 8 } else { 0 };
    if is_common {
        pos += 24;
    }
    let read_u64 = |buf: &[u8], pos: &mut usize| -> std::io::Result<u64> {
        if *pos + 8 > buf.len() {
            return Err(bad("truncated checkpoint"));
        }
        let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        Ok(v)
    };
    let vocab_len = usize::try_from(read_u64(&buf, &mut pos)?)
        .map_err(|_| bad("tokenizer vocabulary length is out of range"))?;
    if vocab_len > MAX_CHECKPOINT_VOCAB
        || vocab_len > buf.len().saturating_sub(pos) / 4
    {
        return Err(bad("tokenizer vocabulary length exceeds checkpoint bounds"));
    }
    if vocab_len > 0 {
        let base = usize::try_from(read_u64(&buf, &mut pos)?)
            .map_err(|_| bad("tokenizer base vocabulary length is out of range"))?;
        if base == 0 || base > vocab_len {
            return Err(bad("tokenizer base vocabulary length is invalid"));
        }
        let mut vocabulary = Vec::with_capacity(vocab_len);
        for _ in 0..vocab_len {
            if pos + 4 > buf.len() {
                return Err(bad("truncated tokenizer"));
            }
            let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > buf.len() {
                return Err(bad("truncated tokenizer"));
            }
            vocabulary.push(String::from_utf8_lossy(&buf[pos..pos + len]).into_owned());
            pos += len;
        }
        let merges_len = usize::try_from(read_u64(&buf, &mut pos)?)
            .map_err(|_| bad("tokenizer merge count is out of range"))?;
        if merges_len > MAX_CHECKPOINT_VOCAB.saturating_mul(16)
            || merges_len > buf.len().saturating_sub(pos) / 8
        {
            return Err(bad("tokenizer merge count exceeds checkpoint bounds"));
        }
        let mut merges = Vec::with_capacity(merges_len);
        for _ in 0..merges_len {
            if pos + 8 > buf.len() {
                return Err(bad("truncated merges"));
            }
            let a = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            let b = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            merges.push((a, b));
        }
        model.tokenizer =
            Some(BpeTokenizer::from_parts(vocabulary, base, merges).map_err(|e| bad(&e))?);
    }
    let params_bytes = model.params.len().checked_mul(4)
        .ok_or_else(|| bad("checkpoint parameter byte length overflows"))?;
    let params_end = pos.checked_add(params_bytes)
        .filter(|&end| end <= buf.len())
        .ok_or_else(|| bad("truncated checkpoint params"))?;
    for (index, parameter) in model.params.iter_mut().enumerate() {
        let offset = pos + index * 4;
        *parameter = f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
        if !parameter.is_finite() {
            return Err(bad("checkpoint contains non-finite model parameters"));
        }
    }
    pos = params_end;
    let has_jepa_payload =
        is_v4 || is_v5 || common_header.is_some_and(|(has_jepa, _, _, _)| has_jepa);
    let has_ttt_payload = is_v5 || common_header.is_some_and(|(_, has_ttt, _, _)| has_ttt);
    if has_jepa_payload {
        if pos + 8 > buf.len() {
            return Err(bad("truncated JEPA training metadata"));
        }
        model.jepa_training_steps = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
        pos += 8;
    }
    if has_ttt_payload {
        model.ttt_e2e_training_steps = read_u64(&buf, &mut pos)?;
        let rate = u32::try_from(read_u64(&buf, &mut pos)?)
            .map_err(|_| bad("TTT-E2E configured rate is out of range"))?;
        let rate_config = TttHiddenStateConfig {
            inner_learning_rate_micros: rate,
        };
        rate_config.validate().map_err(|e| bad(&e))?;
        let mixer = model
            .ttt_hidden_state
            .as_mut()
            .ok_or_else(|| bad("checkpoint declares TTT-E2E but has no mixer"))?;
        mixer.config = rate_config;
        let mut read_values = |target: &mut [f32]| -> std::io::Result<()> {
            let byte_len = target
                .len()
                .checked_mul(4)
                .ok_or_else(|| bad("TTT-E2E tensor length overflow"))?;
            let end = pos
                .checked_add(byte_len)
                .filter(|&end| end <= buf.len())
                .ok_or_else(|| bad("truncated TTT-E2E tensors"))?;
            for (index, value) in target.iter_mut().enumerate() {
                let offset = pos + index * 4;
                *value = f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
                if !value.is_finite() {
                    return Err(bad("non-finite TTT-E2E tensor"));
                }
            }
            pos = end;
            Ok(())
        };
        read_values(&mut mixer.qkv_projection)?;
        read_values(&mut mixer.qkv_bias)?;
        read_values(&mut mixer.decay_projection)?;
        read_values(&mut mixer.decay_bias)?;
        read_values(&mut mixer.update_projection)?;
        read_values(&mut mixer.initial_state)?;
        read_values(std::slice::from_mut(&mut mixer.update_bias))?;
        read_values(std::slice::from_mut(&mut mixer.inner_learning_rate))?;
        mixer.validate().map_err(|e| bad(&e))?;
    }
    if let Some((_, _, input_version, output_version)) = common_header {
        let alignment_samples = read_u64(&buf, &mut pos)? as usize;
        let trained_bytes = read_u64(&buf, &mut pos)? as usize;
        let embedding_len = read_u64(&buf, &mut pos)? as usize;
        let expected_len = COMMON_INPUT_V1_ROWS
            .checked_mul(model.cfg.hidden)
            .ok_or_else(|| bad("common-input tensor size overflow"))?;
        if embedding_len != expected_len || trained_bytes > 256 {
            return Err(bad("common-input tensor shape is invalid"));
        }
        let byte_len = embedding_len
            .checked_mul(4)
            .ok_or_else(|| bad("common-input tensor byte size overflow"))?;
        let end = pos
            .checked_add(byte_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| bad("truncated common-input tensor"))?;
        let mut embeddings = Vec::with_capacity(embedding_len);
        for chunk in buf[pos..end].chunks_exact(4) {
            let value = f32::from_le_bytes(chunk.try_into().unwrap());
            if !value.is_finite() {
                return Err(bad("non-finite common-input tensor"));
            }
            embeddings.push(value);
        }
        pos = end;
        let mut output_trained_bytes = [false; 256];
        if is_v7 {
            if pos + 32 > buf.len() {
                return Err(bad("truncated KEIMKRN7 byte-output eligibility mask"));
            }
            for (byte, trained) in output_trained_bytes.iter_mut().enumerate() {
                *trained = (buf[pos + byte / 8] & (1 << (byte % 8))) != 0;
            }
            pos += 32;
        }
        let output_mask_matches_version = if output_version == COMMON_OUTPUT_BYTE_GENERATION_VERSION
        {
            output_trained_bytes.iter().any(|&trained| trained)
        } else {
            output_trained_bytes.iter().all(|&trained| !trained)
        };
        if !output_mask_matches_version {
            return Err(bad(
                "byte-output representation version and mask do not match",
            ));
        }
        model.common_input_encoder = Some(CommonInputEncoder {
            version: input_version,
            output_representation_version: output_version,
            embeddings,
            alignment_samples,
            trained_bytes,
            output_trained_bytes,
        });
    }
    if is_v4 || is_v5 || is_common {
        if pos != buf.len() {
            return Err(bad(if is_common {
                "trailing common-input checkpoint payload"
            } else {
                "trailing JEPA/TTT-E2E checkpoint payload"
            }));
        }
    }
    Ok(model)
}

/// Peak RSS of this process in KiB (Linux /proc), 0 if unavailable.
pub fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

/// Dense-baseline hidden size whose learned parameter count best matches
/// (does not exceed by much) the procedural model's learned count.
pub fn matched_dense_config(target_params: usize, layers: usize, vocab: usize) -> KeimConfig {
    let mut best = KeimConfig {
        vocab,
        hidden: 16,
        layers,
        dense: true,
        ..Default::default()
    };
    let mut best_diff = usize::MAX;
    for hidden in (16..=160).step_by(4) {
        let cfg = KeimConfig {
            vocab,
            hidden,
            layers,
            dense: true,
            ..Default::default()
        };
        let n = KeimModel::new(cfg.clone()).learned_params();
        let diff = n.abs_diff(target_params);
        if diff < best_diff {
            best_diff = diff;
            best = cfg;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    fn small() -> KeimConfig {
        KeimConfig {
            vocab: 192,
            hidden: 32,
            heads: 2,
            layers: 2,
            basis_k: 3,
            rank: 2,
            emb_dim: 4,
            ..Default::default()
        }
    }
    fn small_model() -> KeimModel {
        let tasks = gen_tasks(200, false, 3);
        let text: String = tasks
            .iter()
            .map(|t| format!("{}{}\n", t.prompt, t.answer))
            .collect();
        let tok = train_tokenizer(&text, 192).unwrap();
        let mut cfg = small();
        cfg.vocab = tok.vocabulary().len();
        let mut model = KeimModel::new(cfg);
        model.tokenizer = Some(tok);
        model
    }

    #[test]
    fn checkpoint_loader_rejects_hostile_dimensions_and_non_finite_parameters() {
        let base = std::env::temp_dir().join(format!(
            "keimkern-checkpoint-validation-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let model = KeimModel::new(small());
        let mut bytes = serialize_checkpoint(&model);

        // hidden dimension is config field 1 (the second u64 after the magic).
        bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&base, &bytes).unwrap();
        assert!(load_checkpoint(base.to_str().unwrap()).is_err());

        let mut bytes = serialize_checkpoint(&model);
        // v2 header is 120 bytes, followed by the empty tokenizer length.
        bytes[128..132].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&base, &bytes).unwrap();
        let error = load_checkpoint(base.to_str().unwrap()).unwrap_err();
        assert!(error.to_string().contains("non-finite"));
        let _ = std::fs::remove_file(base);
    }

    #[test]
    fn checkpoint_model_budget_uses_checked_arithmetic_and_bounds() {
        let mut cfg = small();
        cfg.vocab = usize::MAX;
        assert!(validate_checkpoint_config(&cfg, false, false).is_err());
        cfg = small();
        cfg.hidden = usize::MAX;
        assert!(checked_checkpoint_model_parameters(&cfg, true, true).is_none());
    }

    #[test]
    fn rosa_sulora_inference_gpu_dispatch_matches_cpu_reference() {
        let model = KeimModel::new(small());
        let specs = model.all_specs();
        let gates = model.alpha_gates(ROLE_CHAT);
        let h = model.cfg.hidden;
        let x_in: Vec<f32> = (0..h).map(|i| (i as f32 * 0.13).sin()).collect();
        let inp: Vec<f32> = (0..h).map(|i| (i as f32 * 0.07).cos()).collect();
        let history = [0x55aau16, 0x0f0fu16, 0x3333u16];
        let cpu = model.comp_forward(
            3,
            &x_in,
            &inp,
            &[],
            &history,
            0.0,
            false,
            |idx, input, output| model.matvec_infer(idx, &specs[idx], &gates, input, output),
        );
        let dispatched = model.comp_forward(
            3,
            &x_in,
            &inp,
            &[],
            &history,
            0.0,
            true,
            |idx, input, output| model.matvec_infer(idx, &specs[idx], &gates, input, output),
        );
        for (actual, expected) in dispatched.0.iter().zip(&cpu.0) {
            assert!((actual - expected).abs() < 5.0e-4, "{actual} != {expected}");
        }
    }

    #[test]
    fn dense_inference_gpu_dispatch_matches_cpu_reference() {
        let mut config = small();
        config.dense = true;
        let model = KeimModel::new(config);
        let specs = model.all_specs();
        let spec = &specs[0];
        let x: Vec<f32> = (0..spec.cols)
            .map(|index| (index as f32 * 0.19).sin())
            .collect();
        let mut actual = vec![0.0; spec.rows];
        model.matvec_infer(0, spec, &[], &x, &mut actual);
        for row in 0..spec.rows {
            let weights = &model.params[spec.w_off + row * spec.cols..][..spec.cols];
            let expected = model.params[spec.b_off + row]
                + weights
                    .iter()
                    .zip(&x)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>();
            assert!(
                (actual[row] - expected).abs() < 2.0e-5,
                "{} != {expected}",
                actual[row]
            );
        }
    }

    #[test]
    fn prepared_adam_trainer_wrapper_matches_cpu_reference() {
        let mut parameters = vec![0.4, -0.8, 1.2, 0.0];
        let mut first_moment = vec![0.0; parameters.len()];
        let mut second_moment = vec![0.0; parameters.len()];
        let gradient = [0.2, -0.1, 0.3, -0.4];
        let mut expected = crate::gpu::AdamState {
            parameters: parameters.clone(),
            first_moment: first_moment.clone(),
            second_moment: second_moment.clone(),
        };
        let update = crate::gpu::AdamUpdate::keimkern(0.001, 3).unwrap();
        crate::gpu::cpu_adam_update(&mut expected, &gradient, update).unwrap();
        assert!(apply_prepared_adam_with_gpu(
            &mut parameters,
            &mut first_moment,
            &mut second_moment,
            &gradient,
            0.001,
            3,
        ));
        for (actual, expected) in parameters
            .iter()
            .zip(&expected.parameters)
            .chain(first_moment.iter().zip(&expected.first_moment))
            .chain(second_moment.iter().zip(&expected.second_moment))
        {
            assert!((actual - expected).abs() < 2.0e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn state_matrix_inference_keeps_serializable_cpu_state() {
        let model = KeimModel::new(small());
        let mut state = model.new_state(ROLE_CHAT);
        let first: Vec<f32> = (0..model.cfg.hidden)
            .map(|index| (index as f32 * 0.17).sin())
            .collect();
        let (logits, hidden) = model.step_embedding_with_hidden(&mut state, &first);
        assert_eq!(logits.len(), model.cfg.vocab);
        assert_eq!(hidden.len(), model.cfg.hidden);
        assert!(logits.iter().chain(&hidden).all(|value| value.is_finite()));
        assert!(state.mat[0].iter().all(|value| value.is_finite()));

        let encoded = state.to_bytes(&model);
        let mut restored = KeimState::from_bytes(&model, &encoded).unwrap();
        let next: Vec<f32> = (0..model.cfg.hidden)
            .map(|index| (index as f32 * 0.11).cos())
            .collect();
        let expected = model.step_embedding(&mut state, &next);
        let actual = model.step_embedding(&mut restored, &next);
        assert_eq!(actual, expected);
    }

    #[test]
    fn common_input_v1_migration_preserves_legacy_load_and_roundtrips_keimkrn6() {
        let legacy_path = std::env::temp_dir().join(format!(
            "keimkern-common-input-legacy-{}.ckpt",
            std::process::id()
        ));
        let source = small_model();
        let mut legacy = KeimModel::new_legacy(source.cfg.clone());
        let legacy_param_len = legacy.params.len();
        legacy
            .params
            .copy_from_slice(&source.params[..legacy_param_len]);
        legacy.tokenizer = source.tokenizer.clone();
        save_checkpoint(&legacy, legacy_path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&legacy_path).unwrap()[..8], MAGIC);
        let mut model = load_checkpoint(legacy_path.to_str().unwrap()).unwrap();
        assert_eq!(model.common_input_version(), None);
        model.enable_common_input_v1(2, 0.03).unwrap();
        assert_eq!(model.common_input_version(), Some(COMMON_INPUT_V1_VERSION));
        assert_eq!(
            model.common_output_representation_version(),
            Some(COMMON_OUTPUT_NATIVE_BPE_VERSION)
        );
        let encoder = model
            .common_input_encoder
            .as_ref()
            .unwrap()
            .embeddings
            .clone();
        model.enable_common_input_v1(1, 0.5).unwrap();
        assert_eq!(
            model.common_input_encoder.as_ref().unwrap().embeddings,
            encoder
        );

        let path = std::env::temp_dir().join(format!(
            "keimkern-common-input-v1-{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&model, path.to_str().unwrap()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], MAGIC6);
        let loaded = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(loaded.common_input_version(), Some(COMMON_INPUT_V1_VERSION));
        assert_eq!(
            loaded.common_output_representation_version(),
            Some(COMMON_OUTPUT_NATIVE_BPE_VERSION)
        );
        assert_eq!(
            loaded.common_input_encoder.as_ref().unwrap().embeddings,
            encoder
        );
        assert_eq!(loaded.params, model.params);

        let truncated = path.with_extension("truncated.ckpt");
        std::fs::write(&truncated, &bytes[..bytes.len() - 1]).unwrap();
        assert!(load_checkpoint(truncated.to_str().unwrap()).is_err());
        let bad_version = path.with_extension("bad-version.ckpt");
        let mut unsupported = bytes.clone();
        unsupported[136..144].copy_from_slice(&2u64.to_le_bytes());
        std::fs::write(&bad_version, unsupported).unwrap();
        assert!(load_checkpoint(bad_version.to_str().unwrap()).is_err());
        let non_finite = path.with_extension("non-finite.ckpt");
        let mut invalid_tensor = bytes;
        let end = invalid_tensor.len();
        invalid_tensor[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&non_finite, invalid_tensor).unwrap();
        assert!(load_checkpoint(non_finite.to_str().unwrap()).is_err());
        let _ = std::fs::remove_file(legacy_path);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(truncated);
        let _ = std::fs::remove_file(bad_version);
        let _ = std::fs::remove_file(non_finite);
    }

    #[test]
    fn common_text_event_segmentation_matches_seeded_prompt_and_distinguishes_typed_events() {
        let mut model = small_model();
        model.enable_common_input_v1(2, 0.03).unwrap();

        // Seeded/API prompt absorption passes the complete byte string, while
        // GGUF may deliver the same bytes split at arbitrary source-token edges.
        let mut full_state = model.new_state(ROLE_CHAT);
        let full_logits =
            step_generation_prompt(&model, &mut full_state, "lossless input").unwrap();
        let mut split_state = model.new_state(ROLE_CHAT);
        let mut split_logits = Vec::new();
        for bytes in [b"loss".as_slice(), b"less ".as_slice(), b"input".as_slice()] {
            split_logits = model
                .step_common_input(
                    &mut split_state,
                    &UniversalInputToken::TextBytes(bytes.to_vec()),
                )
                .unwrap();
        }
        assert_eq!(full_logits, split_logits);

        let make_special = |kind| {
            UniversalInputToken::ModelSpecial(ModelSpecialToken {
                model_fingerprint: 0x1234,
                token_id: 7,
                kind,
            })
        };
        let mut control_state = model.new_state(ROLE_CHAT);
        let control = model
            .step_common_input(&mut control_state, &make_special(ModelSpecialKind::Control))
            .unwrap();
        let mut eog_state = model.new_state(ROLE_CHAT);
        let eog = model
            .step_common_input(
                &mut eog_state,
                &make_special(ModelSpecialKind::EndOfGeneration),
            )
            .unwrap();
        assert!(control.iter().zip(&eog).any(|(a, b)| (a - b).abs() > 1e-8));

        let mut opaque_state = model.new_state(ROLE_CHAT);
        let opaque = model
            .step_common_input(
                &mut opaque_state,
                &UniversalInputToken::ModelToken(ModelTokenIdentity {
                    model_fingerprint: 0x1234,
                    token_id: 9,
                    raw_bytes: vec![0xff, 0x00, 0x80],
                }),
            )
            .unwrap();
        assert!(!opaque.is_empty());
        assert!(opaque.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn online_checkpoint_update_migrates_legacy_and_preserves_common_encoder() {
        let source = small_model();
        let mut legacy = KeimModel::new_legacy(source.cfg.clone());
        let legacy_param_len = legacy.params.len();
        legacy
            .params
            .copy_from_slice(&source.params[..legacy_param_len]);
        legacy.tokenizer = source.tokenizer.clone();
        let path = std::env::temp_dir().join(format!(
            "keimkern-online-common-input-{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&legacy, path.to_str().unwrap()).unwrap();
        let mut live = load_checkpoint(path.to_str().unwrap()).unwrap();
        let task = gen_tasks(1, false, 3).remove(0);

        let (report, _) = train_online_turn_and_save(
            &mut live,
            &task.prompt,
            &task.answer,
            task.role,
            path.to_str().unwrap(),
        )
        .unwrap();
        assert!(report.tokens > 0);
        assert_eq!(&std::fs::read(&path).unwrap()[..8], MAGIC6);
        let persisted = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(
            persisted.common_input_version(),
            Some(COMMON_INPUT_V1_VERSION)
        );
        assert_eq!(
            persisted.common_input_encoder.as_ref().unwrap().embeddings,
            live.common_input_encoder.as_ref().unwrap().embeddings
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn unlimited_generation_still_honors_callback_stop() {
        let model = small_model();
        let mut state = model.new_state(ROLE_CHAT);
        let params = SamplingParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            max_tokens: 0,
            stop: Vec::new(),
            seed: 42,
        };
        let mut pieces = 0usize;
        let report = generate_streaming(&model, &mut state, Some(ROLE_CHAT), "Q:", &params, |_| {
            pieces += 1;
            pieces < 2
        });

        assert_eq!(report.stopped_by, "callback");
        assert_eq!(report.tokens, 2);
        assert_eq!(pieces, 2);
    }

    #[test]
    fn titans_mal_is_bounded_persistent_and_disabled_for_tier3_bridge() {
        let mut model = small_model();
        let mut state = model.new_state(ROLE_CHAT);
        let mut x = vec![0.2; model.cfg.hidden];
        state.set_titans_surprise_threshold(0.005);
        model.titans_mal_step(&mut x, &mut state.titans);
        assert_eq!(state.titans_mal_steps(), 1);
        assert!(x.iter().all(|value| value.is_finite()));
        assert!(state.titans.memory.iter().all(|value| value.abs() <= 4.0));
        assert!(state.titans.momentum.iter().all(|value| value.abs() <= 0.5));
        assert!(state.titans.memory.iter().any(|value| *value != 0.0));

        let snapshot = state.to_bytes(&model);
        let restored = KeimState::from_bytes(&model, &snapshot).expect("restore Titans state");
        assert_eq!(restored.titans.memory, state.titans.memory);
        assert_eq!(restored.titans.momentum, state.titans.momentum);
        assert_eq!(restored.titans_mal_steps(), 1);

        let mut gated_state = model.new_state(ROLE_CHAT);
        gated_state.set_titans_surprise_threshold(4.0);
        let mut low_surprise = vec![0.2; model.cfg.hidden];
        model.titans_mal_step(&mut low_surprise, &mut gated_state.titans);
        assert!(gated_state.titans.memory.iter().all(|value| *value == 0.0));
        assert_eq!(gated_state.titans_mal_steps(), 1);

        model.enable_common_input_v1(32, 0.03).unwrap();
        let mut pseudo_state = model.new_state(ROLE_CHAT);
        assert!(model.absorb_text(&mut pseudo_state, "User: hello") > 0);
        assert_eq!(pseudo_state.titans_mal_steps(), 0);

        model.set_titans_mal_enabled(false);
        assert!(!model.runtime_layer_order().iter().any(|name| name.contains("Titans MAL")));
        let mut tier3_state = model.new_state(ROLE_CHAT);
        let before = vec![0.2; model.cfg.hidden];
        let mut tier3_x = before.clone();
        model.titans_mal_step(&mut tier3_x, &mut tier3_state.titans);
        assert_eq!(tier3_x, before);
        assert_eq!(tier3_state.titans_mal_steps(), 0);
    }

    #[test]
    fn jepa_predictor_changes_legacy_forward_and_records_state_steps() {
        let full_model = small_model();
        let mut jepa_model = KeimModel::new_with_components(full_model.cfg.clone(), true, false);
        let jepa_params_len = jepa_model.params.len();
        jepa_model
            .params
            .copy_from_slice(&full_model.params[..jepa_params_len]);
        jepa_model.tokenizer = full_model.tokenizer.clone();
        let legacy_len = jepa_model.jepa_off.expect("JEPA offset");
        let mut legacy = KeimModel::new_legacy(jepa_model.cfg.clone());
        legacy
            .params
            .copy_from_slice(&jepa_model.params[..legacy_len]);
        legacy.tokenizer = jepa_model.tokenizer.clone();
        let token = jepa_model
            .tokenizer
            .as_ref()
            .unwrap()
            .encode("Q")
            .first()
            .copied()
            .unwrap();
        let embedding = jepa_model.token_embedding(token).unwrap();
        let mut legacy_state = legacy.new_state(ROLE_CHAT);
        let mut jepa_state = jepa_model.new_state(ROLE_CHAT);
        let legacy_logits = legacy.step_embedding(&mut legacy_state, &embedding);
        let jepa_logits = jepa_model.step_embedding(&mut jepa_state, &embedding);
        assert_eq!(legacy_state.jepa_steps(), 0);
        assert_eq!(jepa_state.jepa_steps(), 1);
        assert!(
            legacy_logits
                .iter()
                .zip(jepa_logits.iter())
                .any(|(a, b)| (a - b).abs() > 1e-8),
            "JEPA must influence the readout, not only metadata"
        );
    }

    #[test]
    fn ttt_e2e_changes_shared_forward_and_records_state_steps() {
        let full_model = small_model();
        let mut jepa_only = KeimModel::new_with_components(full_model.cfg.clone(), true, false);
        let jepa_params_len = jepa_only.params.len();
        jepa_only
            .params
            .copy_from_slice(&full_model.params[..jepa_params_len]);
        jepa_only.tokenizer = full_model.tokenizer.clone();
        let token = full_model
            .tokenizer
            .as_ref()
            .unwrap()
            .encode("Q")
            .first()
            .copied()
            .unwrap();
        let embedding = full_model.token_embedding(token).unwrap();
        let mut jepa_state = jepa_only.new_state(ROLE_CHAT);
        let mut full_state = full_model.new_state(ROLE_CHAT);
        let jepa_logits = jepa_only.step_embedding(&mut jepa_state, &embedding);
        let full_logits = full_model.step_embedding(&mut full_state, &embedding);
        assert_eq!(jepa_state.ttt_e2e_steps(), 0);
        assert_eq!(full_state.ttt_e2e_steps(), 1);
        assert_eq!(full_state.jepa_steps(), 1);
        assert!(
            jepa_logits
                .iter()
                .zip(full_logits.iter())
                .any(|(a, b)| (a - b).abs() > 1e-8),
            "TTT-E2E recurrence must influence the shared readout"
        );
        let order = full_model.runtime_layer_order();
        assert!(order.iter().any(|layer| layer.contains("TTT-E2E")));
        let titans_position = order
            .iter()
            .position(|layer| layer.contains("Titans MAL"))
            .expect("Titans MAL layer in runtime schedule");
        let jepa_position = order
            .iter()
            .position(|layer| layer.contains("JEPA"))
            .expect("JEPA layer in runtime schedule");
        let gated_delta_position = order
            .iter()
            .position(|layer| layer.contains("GatedDeltaNet"))
            .expect("Gated DeltaNet in runtime schedule");
        assert!(gated_delta_position < titans_position && titans_position < jepa_position);
    }

    #[test]
    fn legacy_upgrade_jointly_trains_jepa_ttt_and_persists_keimkrn6() {
        let source = small_model();
        let base_param_len = source.jepa_off.expect("JEPA offset");
        let mut legacy = KeimModel::new_legacy(source.cfg.clone());
        legacy
            .params
            .copy_from_slice(&source.params[..base_param_len]);
        legacy.tokenizer = source.tokenizer.clone();
        let legacy_path =
            std::env::temp_dir().join(format!("keimkern-jepa-legacy-{}.ckpt", std::process::id()));
        save_checkpoint(&legacy, legacy_path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&legacy_path).unwrap()[..8], b"KEIMKRN2");

        let loaded = load_checkpoint(legacy_path.to_str().unwrap()).unwrap();
        assert!(!loaded.jepa_enabled());
        let preserved_prefix = loaded.params.clone();
        let mut upgraded = loaded.upgrade_for_chimera_training().unwrap();
        assert!(upgraded.jepa_enabled());
        assert!(upgraded.ttt_e2e_enabled());
        assert_eq!(upgraded.jepa_training_steps(), 0);
        assert_eq!(upgraded.ttt_e2e_training_steps(), 0);
        assert_eq!(
            &upgraded.params[..preserved_prefix.len()],
            &preserved_prefix
        );

        let jepa_off = upgraded.jepa_off.unwrap();
        let jepa_before = upgraded.params[jepa_off..].to_vec();
        let ttt_before = upgraded.ttt_hidden_state.clone().unwrap();
        let tokenizer = upgraded.tokenizer.as_ref().unwrap();
        let task = gen_tasks(1, false, 3).remove(0);
        let example = task.example(tokenizer);
        train(&mut upgraded, &[example], 1, 1, 2e-3, 42, 0);
        assert_eq!(upgraded.jepa_training_steps(), 1);
        assert_eq!(upgraded.ttt_e2e_training_steps(), 1);
        assert!(
            upgraded.params[jepa_off..]
                .iter()
                .zip(jepa_before.iter())
                .any(|(after, before)| (after - before).abs() > 1e-9),
            "the optimizer must change JEPA weights"
        );
        let ttt_after = upgraded.ttt_hidden_state.as_ref().unwrap();
        assert_ne!(
            ttt_after, &ttt_before,
            "the optimizer must update TTT-E2E parameters"
        );

        let joint_path = legacy_path.with_file_name(format!(
            "keimkern-jepa-ttt-trained-{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&upgraded, joint_path.to_str().unwrap()).unwrap();
        let serialized = std::fs::read(&joint_path).unwrap();
        assert_eq!(&serialized[..8], MAGIC6);
        let restored = load_checkpoint(joint_path.to_str().unwrap()).unwrap();
        assert!(restored.jepa_enabled());
        assert!(restored.ttt_e2e_enabled());
        assert_eq!(restored.jepa_training_steps(), 1);
        assert_eq!(restored.ttt_e2e_training_steps(), 1);
        assert_eq!(
            restored.common_input_version(),
            Some(COMMON_INPUT_V1_VERSION)
        );
        assert_eq!(&restored.params[jepa_off..], &upgraded.params[jepa_off..]);
        assert_eq!(restored.ttt_hidden_state, upgraded.ttt_hidden_state);
        let _ = std::fs::remove_file(legacy_path);
        let _ = std::fs::remove_file(joint_path);
    }

    #[test]
    fn keimkrn4_jepa_only_checkpoints_remain_loadable() {
        let source = small_model();
        let mut jepa_only = KeimModel::new_with_components(source.cfg.clone(), true, false);
        let jepa_params_len = jepa_only.params.len();
        jepa_only
            .params
            .copy_from_slice(&source.params[..jepa_params_len]);
        jepa_only.tokenizer = source.tokenizer.clone();
        jepa_only.jepa_training_steps = 3;
        let path = std::env::temp_dir().join(format!(
            "keimkern-jepa-v4-compat-{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&jepa_only, path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&path).unwrap()[..8], b"KEIMKRN4");
        let loaded = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert!(loaded.jepa_enabled());
        assert_eq!(loaded.jepa_training_steps(), 3);
        assert!(!loaded.ttt_e2e_enabled());
        assert_eq!(loaded.params, jepa_only.params);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn keimkrn5_rejects_invalid_ttt_config_tensors_and_trailing_bytes() {
        let model = small_model();
        let base = std::env::temp_dir().join(format!(
            "keimkern-ttt-invalid-base-{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&model, base.to_str().unwrap()).unwrap();
        let original = std::fs::read(&base).unwrap();
        let rate_offset = 8 + 112 + 8 + tokenizer_bytes(&model) + model.params.len() * 4 + 16;

        let mut invalid_rate = original.clone();
        let invalid_rate_value =
            (crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as u64 + 1).to_le_bytes();
        invalid_rate[rate_offset..rate_offset + 8].copy_from_slice(&invalid_rate_value);
        let invalid_rate_path = base.with_file_name(format!(
            "keimkern-ttt-invalid-rate-{}.ckpt",
            std::process::id()
        ));
        std::fs::write(&invalid_rate_path, invalid_rate).unwrap();
        assert!(load_checkpoint(invalid_rate_path.to_str().unwrap())
            .err()
            .expect("invalid configured rate rejected")
            .to_string()
            .contains("TTT-E2E Hidden State inner update rate"));

        let mut non_finite = original.clone();
        let end = non_finite.len();
        non_finite[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        let non_finite_path = base.with_file_name(format!(
            "keimkern-ttt-nonfinite-{}.ckpt",
            std::process::id()
        ));
        std::fs::write(&non_finite_path, non_finite).unwrap();
        assert!(load_checkpoint(non_finite_path.to_str().unwrap())
            .err()
            .expect("non-finite tensor rejected")
            .to_string()
            .contains("non-finite TTT-E2E tensor"));

        let trailing_path =
            base.with_file_name(format!("keimkern-ttt-trailing-{}.ckpt", std::process::id()));
        let mut trailing = original;
        trailing.push(0);
        std::fs::write(&trailing_path, trailing).unwrap();
        assert!(load_checkpoint(trailing_path.to_str().unwrap())
            .err()
            .expect("trailing bytes rejected")
            .to_string()
            .contains("trailing JEPA/TTT-E2E checkpoint payload"));

        for path in [base, invalid_rate_path, non_finite_path, trailing_path] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn legacy_keimkrn3_checkpoints_remain_loadable_and_upgradable() {
        let source = small_model();
        let mut cfg = source.cfg.clone();
        cfg.alpha_hyper_rank = 1;
        let mut legacy = KeimModel::new_legacy(cfg);
        legacy.tokenizer = source.tokenizer.clone();
        let path = std::env::temp_dir().join(format!(
            "keimkern-jepa-legacy-v3-{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&legacy, path.to_str().unwrap()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], b"KEIMKRN3");

        let loaded = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert!(!loaded.jepa_enabled());
        assert_eq!(loaded.cfg.alpha_hyper_rank, 1);
        assert_eq!(loaded.params, legacy.params);
        let upgraded = loaded.upgrade_for_jepa_training().unwrap();
        assert!(upgraded.jepa_enabled());
        assert_eq!(&upgraded.params[..legacy.params.len()], &legacy.params);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn legacy_keimstate_v1_v2_v3_load_and_keimst4_persists_joint_recurrence() {
        let full_model = small_model();
        let mut legacy_model = KeimModel::new_legacy(full_model.cfg.clone());
        let legacy_params_len = legacy_model.params.len();
        legacy_model
            .params
            .copy_from_slice(&full_model.params[..legacy_params_len]);
        legacy_model.tokenizer = full_model.tokenizer.clone();

        let legacy_state = legacy_model.new_state(ROLE_CHAT);
        let mut v2_bytes = legacy_state.to_bytes(&legacy_model);
        assert_eq!(&v2_bytes[..8], b"KEIMST4\0");
        let v4_titans_payload = 24 + 8 * full_model.cfg.hidden;
        v2_bytes.truncate(v2_bytes.len() - v4_titans_payload);
        v2_bytes[..8].copy_from_slice(b"KEIMST3\0");
        assert!(legacy_state.jepa_state.is_empty());
        assert!(legacy_state.ttt_state.is_empty());
        let restored_legacy_v3 = KeimState::from_bytes(&legacy_model, &v2_bytes).unwrap();
        assert_eq!(restored_legacy_v3.titans_mal_steps(), 0);
        assert!(restored_legacy_v3.titans.memory.iter().all(|value| *value == 0.0));
        v2_bytes.truncate(v2_bytes.len() - 12); // KEIMST2 omits TTT state + counter
        v2_bytes[..8].copy_from_slice(b"KEIMST2\0");
        let restored_legacy_v2 = KeimState::from_bytes(&legacy_model, &v2_bytes).unwrap();
        assert!(restored_legacy_v2.jepa_state.is_empty());
        assert_eq!(restored_legacy_v2.jepa_steps(), 0);
        assert!(restored_legacy_v2.ttt_state.is_empty());

        let mut v1_bytes = v2_bytes.clone();
        v1_bytes.truncate(v1_bytes.len() - 12); // KEIMST1 omits JEPA state + counter
        v1_bytes[..8].copy_from_slice(b"KEIMST1\0");
        let restored_legacy_v1 = KeimState::from_bytes(&legacy_model, &v1_bytes).unwrap();
        assert!(restored_legacy_v1.jepa_state.is_empty());
        assert_eq!(restored_legacy_v1.jepa_steps(), 0);
        let restored_for_full = KeimState::from_bytes(&full_model, &v1_bytes).unwrap();
        assert_eq!(restored_for_full.jepa_state.len(), full_model.cfg.hidden);
        assert!(restored_for_full
            .jepa_state
            .iter()
            .all(|value| *value == 0.0));
        assert_eq!(
            restored_for_full.ttt_state,
            full_model.ttt_hidden_state.as_ref().unwrap().initial_state
        );
        assert_eq!(restored_for_full.ttt_e2e_steps(), 0);

        let mut jepa_only = KeimModel::new_with_components(full_model.cfg.clone(), true, false);
        let jepa_params_len = jepa_only.params.len();
        jepa_only
            .params
            .copy_from_slice(&full_model.params[..jepa_params_len]);
        let token = jepa_only
            .tokenizer
            .as_ref()
            .unwrap_or(full_model.tokenizer.as_ref().unwrap())
            .encode("Q")
            .first()
            .copied()
            .unwrap();
        let embedding = jepa_only.token_embedding(token).unwrap();
        let mut jepa_state = jepa_only.new_state(ROLE_CHAT);
        jepa_only.step_embedding(&mut jepa_state, &embedding);
        let mut jepa_v2 = jepa_state.to_bytes(&jepa_only);
        assert_eq!(&jepa_v2[..8], b"KEIMST4\0");
        jepa_v2.truncate(jepa_v2.len() - v4_titans_payload);
        jepa_v2[..8].copy_from_slice(b"KEIMST3\0");
        jepa_v2.truncate(jepa_v2.len() - 12);
        jepa_v2[..8].copy_from_slice(b"KEIMST2\0");
        let restored_jepa_v2 = KeimState::from_bytes(&jepa_only, &jepa_v2).unwrap();
        assert_eq!(restored_jepa_v2.jepa_state, jepa_state.jepa_state);
        assert_eq!(restored_jepa_v2.jepa_steps(), 1);
        let restored_joint_from_v2 = KeimState::from_bytes(&full_model, &jepa_v2).unwrap();
        assert_eq!(restored_joint_from_v2.jepa_state, jepa_state.jepa_state);
        assert_eq!(
            restored_joint_from_v2.ttt_state,
            full_model.ttt_hidden_state.as_ref().unwrap().initial_state
        );
        assert_eq!(restored_joint_from_v2.ttt_e2e_steps(), 0);

        let mut active_state = full_model.new_state(ROLE_CHAT);
        full_model.step_embedding(&mut active_state, &embedding);
        assert_eq!(active_state.jepa_steps(), 1);
        assert_eq!(active_state.ttt_e2e_steps(), 1);
        let v3_bytes = active_state.to_bytes(&full_model);
        assert_eq!(&v3_bytes[..8], b"KEIMST4\0");
        assert!(active_state.titans_mal_steps() > 0);
        let restored_active = KeimState::from_bytes(&full_model, &v3_bytes).unwrap();
        assert_eq!(restored_active.jepa_state, active_state.jepa_state);
        assert_eq!(restored_active.jepa_steps(), active_state.jepa_steps());
        assert_eq!(restored_active.ttt_state, active_state.ttt_state);
        assert_eq!(
            restored_active.ttt_e2e_steps(),
            active_state.ttt_e2e_steps()
        );
        assert_eq!(restored_active.titans.memory, active_state.titans.memory);
        assert_eq!(restored_active.titans.momentum, active_state.titans.momentum);
        assert_eq!(restored_active.titans_mal_steps(), active_state.titans_mal_steps());
        assert_eq!(
            restored_active.titans.surprise_threshold,
            active_state.titans.surprise_threshold
        );
    }

    #[test]
    fn tool_json_grammar_accepts_supported_shapes_and_prefixes() {
        for complete in [
            r#"{"tool":"search","path":"src/lib.rs"}"#,
            r#"{"tool":"search","query":"corpus semantics"}"#,
            r#"{"tool":"read","args":{"path":"src/lib.rs"}}"#,
            r#"{"tool":"search","args":{"query":"local index","path":"src/lib.rs"}}"#,
        ] {
            assert!(
                tool_json_prefix_valid(complete),
                "invalid prefix: {complete}"
            );
            assert!(tool_json_complete(complete), "incomplete call: {complete}");
        }
        for prefix in [
            "{",
            "{\"tool\":\"",
            "{\"tool\":\"search\"",
            "{\"tool\":\"search\",\"path\":\"",
            "{\"tool\":\"read\",\"args\":{\"path\":\"src/",
            "{\"tool\":\"search\",\"args\":{\"query\":\"x\",",
            "{\"tool\":\"read\",\"args\":{\"path\":\"src/lib.rs\"}",
        ] {
            assert!(
                tool_json_prefix_valid(prefix),
                "rejected valid prefix: {prefix}"
            );
            assert!(
                !tool_json_complete(prefix),
                "accepted incomplete call: {prefix}"
            );
        }
    }

    #[test]
    fn tool_json_grammar_rejects_invalid_or_unsupported_shapes() {
        let invalid_calls = [
            "not json",
            r#"{"tool":"","path":"src/lib.rs"}"#,
            r#"{"tool":"search","path":"src/lib.rs","query":"extra"}"#,
            r#"{"tool":"read","args":{}}"#,
            r#"{"tool":"read","args":{"path":7}}"#,
            r#"{"tool":"read","args":{"path":"src/lib.rs"},"extra":true}"#,
        ];
        for bad_call in invalid_calls {
            assert!(
                !tool_json_prefix_valid(bad_call),
                "accepted invalid prefix: {bad_call}"
            );
            assert!(
                !tool_json_complete(bad_call),
                "accepted invalid call: {bad_call}"
            );
        }
    }

    #[test]
    fn basis_is_deterministic_ternary() {
        for k in 0..3 {
            for r in 0..8 {
                for c in 0..8 {
                    let v = basis_trit(42, k, r, c);
                    assert!(v == -1.0 || v == 0.0 || v == 1.0);
                    assert_eq!(v, basis_trit(42, k, r, c));
                }
            }
        }
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn active_batch_grad_gpu_head_matches_cpu_oracle_when_adapter_is_available() {
        let model = small_model();
        let tok = model.tokenizer.clone().unwrap();
        let task = gen_tasks(1, false, 81).pop().unwrap();
        let mut example = task.example(&tok);
        example.tokens.truncate(2);
        example.mask.truncate(2);
        example.mask[1] = true;
        let target = example.tokens[1] as usize;
        let other = (target + 1) % model.cfg.vocab;
        let soft: SoftTargets = vec![(0, vec![(target, 0.65), (other, 0.35)])];
        let examples = std::slice::from_ref(&example);
        let soft_batch = std::slice::from_ref(&soft);
        let basis = model.basis_cache();
        let mats = model.materialize_role_mats(&basis);

        let cpu = batch_grad(
            &model,
            &mats,
            &basis,
            examples,
            Some(soft_batch),
            0.7,
            false,
        );
        let gpu_preferred =
            batch_grad(&model, &mats, &basis, examples, Some(soft_batch), 0.7, true);
        if !gpu_preferred.webgpu_head_gradient_used {
            eprintln!("skipping active batch GPU parity: no WebGPU dispatch was available");
            return;
        }
        assert!(
            gpu_preferred.webgpu_dense_backward_used,
            "active output-head dW/dX did not use its GPU kernel"
        );
        assert!(
            gpu_preferred.webgpu_matrix_recurrence_used,
            "active matrix-recurrence backward did not use its GPU kernel"
        );
        assert!(
            gpu_preferred.webgpu_rosa_sulora_backward_used,
            "active ROSA/SuLoRA router backward did not use its GPU kernel"
        );
        if model.jepa_enabled() {
            assert!(
                gpu_preferred.webgpu_active_jepa_used,
                "active JEPA backward did not use its GPU kernel"
            );
        }
        assert!((gpu_preferred.loss - cpu.loss).abs() < 1.0e-10);
        assert_eq!(gpu_preferred.tokens, cpu.tokens);
        assert_eq!(gpu_preferred.examples, cpu.examples);
        for (index, (actual, expected)) in gpu_preferred.grad.iter().zip(&cpu.grad).enumerate() {
            let tolerance = 2.0e-5 + 1.0e-4 * expected.abs().max(actual.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "parameter gradient {index}: kernel {actual} CPU {expected}"
            );
        }
        match (&gpu_preferred.common_input_grad, &cpu.common_input_grad) {
            (Some(actual), Some(expected)) => {
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    let tolerance = 2.0e-5 + 1.0e-4 * expected.abs().max(actual.abs());
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "common-input gradient {index}: kernel {actual} CPU {expected}"
                    );
                }
            }
            (None, None) => {}
            _ => panic!("common-input gradient presence differs"),
        }
        match (&gpu_preferred.ttt_grad, &cpu.ttt_grad) {
            (Some(actual), Some(expected)) => {
                for (index, (actual, expected)) in actual
                    .parameter_values()
                    .iter()
                    .zip(expected.parameter_values())
                    .enumerate()
                {
                    let tolerance = 2.0e-5 + 1.0e-4 * expected.abs().max(actual.abs());
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "TTT gradient {index}: kernel {actual} CPU {expected}"
                    );
                }
            }
            (None, None) => {}
            _ => panic!("TTT gradient presence differs"),
        }
    }

    #[test]
    fn gradient_check() {
        let mut model = small_model();
        let tasks = gen_tasks(3, false, 7);
        let tok = model.tokenizer.clone().unwrap();
        // Single prediction step per example: analytic gradients are exact
        // under stop-gradient state carry (S_prev is the constant init here).
        let examples: Vec<Example> = tasks
            .iter()
            .map(|t| {
                let mut ex = t.example(&tok);
                ex.tokens.truncate(2);
                ex.mask.truncate(2);
                ex.mask[1] = true;
                ex
            })
            .collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = specs.iter().map(|s| model.materialize_train(s)).collect();
        let bg = batch_grad(
            &model,
            &mats,
            &model.basis_cache(),
            &examples,
            None,
            0.0,
            false,
        );
        let loss_of = |m: &KeimModel| -> f64 {
            let ex: Vec<Example> = examples.clone();
            let (l, n) = eval_loss(m, &ex);
            l * n as f64
        };
        // eval_loss uses inference path; batch_grad loss must agree (parity).
        assert!(
            (bg.loss - loss_of(&model)).abs() < 0.05,
            "train/infer loss {} vs {}",
            bg.loss,
            loss_of(&model)
        );
        let mut rng = Rng::new(99);
        let eps = 1e-3f32;
        let mut checked = 0;
        for _ in 0..40 {
            let i = rng.below(model.params.len());
            let orig = model.params[i];
            model.params[i] = orig + eps;
            let lp = loss_of(&model);
            model.params[i] = orig - eps;
            let lm = loss_of(&model);
            model.params[i] = orig;
            let numeric = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let analytic = bg.grad[i];
            if numeric.abs() + analytic.abs() > 1e-3 {
                let rel = (numeric - analytic).abs() / (numeric.abs() + analytic.abs());
                // f32 finite-difference noise dominates tiny gradients.
                assert!(
                    rel < 0.08 || (numeric - analytic).abs() < 2e-3,
                    "param {i}: numeric {numeric} analytic {analytic}"
                );
                checked += 1;
            }
        }
        assert!(checked >= 10, "only {checked} grads checked");
    }
    #[test]
    fn checkpoint_roundtrip_and_generate() {
        let model = small_model();
        let path = std::env::temp_dir().join("keimkern_test.ckpt");
        let bytes = save_checkpoint(&model, path.to_str().unwrap()).unwrap();
        assert_eq!(
            bytes,
            128 + tokenizer_bytes(&model) + model.learned_bytes() + 24
        );
        let loaded = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(loaded.params, model.params);
        assert_eq!(loaded.tokenizer, model.tokenizer);
        let out = generate(&loaded, ROLE_CHAT, "Q: 2+2=\nA: ", 8);
        assert!(out.chars().count() <= 64);
    }

    #[test]
    fn online_turn_masks_context_and_updates_full_model_state() {
        let mut model = small_model();
        model.enable_common_input_v1(2, 0.03).unwrap();
        let query = "Use the supplied facts to select the best answer.";
        let answer = "The answer is 42.";
        let answer_tokens = model
            .tokenizer
            .as_ref()
            .unwrap()
            .encode_lossless(answer)
            .len()
            .min(ONLINE_TURN_MAX_ANSWER_TOKENS);
        let example = online_turn_example(&model, query, answer, ROLE_CHAT).unwrap();
        assert!(
            example.common_input_rows.as_ref().unwrap().len() <= ONLINE_TURN_MAX_COMMON_INPUT_BYTES
        );
        assert_eq!(
            example.common_input_rows.as_ref().unwrap().len() + 1,
            example.tokens.len()
        );
        assert_eq!(
            example.mask.iter().filter(|&&target| target).count(),
            answer_tokens
        );
        let target_positions: Vec<usize> = example
            .mask
            .iter()
            .enumerate()
            .filter_map(|(position, &target)| target.then_some(position))
            .collect();
        assert!(target_positions
            .windows(2)
            .all(|positions| positions[0] < positions[1]));
        assert!(example.mask[..target_positions[0]]
            .iter()
            .all(|target| !target));
        assert!(example
            .common_input_rows
            .as_ref()
            .unwrap()
            .iter()
            .all(|&row| row < 256));

        let old_params = model.params.clone();
        let old_common_embeddings = model
            .common_input_encoder
            .as_ref()
            .unwrap()
            .embeddings
            .clone();
        let old_ttt_hidden_state = model.ttt_hidden_state.clone();
        let old_jepa_steps = model.jepa_training_steps();
        let old_ttt_steps = model.ttt_e2e_training_steps();
        let report = train_online_turn(&mut model, query, answer, ROLE_CHAT).unwrap();
        assert!(report.steps > 0);
        assert!(report.tokens > 0);
        assert_ne!(
            model.params, old_params,
            "full model parameters were not updated"
        );
        assert_ne!(
            model.common_input_encoder.as_ref().unwrap().embeddings,
            old_common_embeddings,
            "common byte embeddings were not updated by online BPTT"
        );
        let group_changed =
            |start: usize, end: usize| model.params[start..end] != old_params[start..end];
        let conv_end = model.conv_off + model.cfg.hidden * model.cfg.conv_width;
        assert!(
            group_changed(model.conv_off, conv_end),
            "LIV convolution weights did not update"
        );
        let specs = model.all_specs();
        for (name, first_spec) in [
            ("State Matrix", 0),
            ("TTT-E2E projection", 4),
            ("Gated-DeltaNet", 8),
        ] {
            let start = specs[first_spec].w_off;
            let last = &specs[first_spec + 3];
            let end = last.b_off + last.rows;
            assert!(
                group_changed(start, end),
                "{name} parameters did not update"
            );
        }
        let rosa_end = model.rosa_off + ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM;
        assert!(
            group_changed(model.rosa_off, rosa_end),
            "ROSA codes did not update"
        );
        let sulora_end = model.sulora_off + SULORA_EXPERTS * SULORA_DIM;
        assert!(
            group_changed(model.sulora_off, sulora_end),
            "SuLoRA expert scales did not update"
        );
        let jepa_off = model.jepa_off.expect("test model includes JEPA");
        assert!(
            group_changed(jepa_off, model.params.len()),
            "JEPA weights did not update"
        );
        assert_ne!(
            model.ttt_hidden_state, old_ttt_hidden_state,
            "TTT-E2E fast-weight parameters did not update"
        );
        assert!(model.jepa_training_steps() > old_jepa_steps);
        assert!(model.ttt_e2e_training_steps() > old_ttt_steps);

        let path =
            std::env::temp_dir().join(format!("keimkern_online_turn_{}.ckpt", std::process::id()));
        save_checkpoint(&model, path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&path).unwrap()[..8], MAGIC6);
        let restored = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(restored.params, model.params);
        assert_eq!(restored.jepa_training_steps(), model.jepa_training_steps());
        assert_eq!(
            restored.ttt_e2e_training_steps(),
            model.ttt_e2e_training_steps()
        );
        assert_eq!(
            restored.common_output_representation_version(),
            Some(COMMON_OUTPUT_BYTE_FALLBACK_VERSION)
        );
        assert!(!restored.common_output_generation_enabled());
        let mut legacy_generation_state = restored.new_state(ROLE_CHAT);
        let legacy_logits =
            step_generation_prompt(&restored, &mut legacy_generation_state, "prompt").unwrap();
        assert_eq!(legacy_logits.len(), restored.cfg.vocab);
        let mut direct_common_state = restored.new_state(ROLE_CHAT);
        let direct_common_logits = restored
            .step_common_input(
                &mut direct_common_state,
                &UniversalInputToken::TextBytes(b"prompt".to_vec()),
            )
            .unwrap();
        assert_eq!(legacy_logits, direct_common_logits);
        assert_eq!(
            legacy_generation_state.to_bytes(&restored),
            direct_common_state.to_bytes(&restored)
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn online_turn_uses_lossless_common_input_and_unrestricted_output_fallback() {
        let mut model = small_model();
        let report = train_online_turn(
            &mut model,
            "private-use input: \u{e000}",
            "Answer.",
            ROLE_CHAT,
        )
        .expect("arbitrary query bytes should reach common-input BPTT");
        assert!(report.tokens > 0);
        assert_eq!(model.common_input_version(), Some(COMMON_INPUT_V1_VERSION));
        let answer = "private-use output: \u{e000}";
        let tokenizer = model.tokenizer.as_ref().unwrap();
        let encoded = tokenizer.encode_lossless(answer);
        assert!(encoded.iter().any(|&id| id >= tokenizer.vocabulary().len()));
        assert_eq!(tokenizer.decode_lossless(&encoded), answer);
        let previous_common_embeddings = model
            .common_input_encoder
            .as_ref()
            .unwrap()
            .embeddings
            .clone();
        let report = train_online_turn(&mut model, "query", answer, ROLE_CHAT)
            .expect("unseen Unicode output should train through byte fallback");

        assert!(report.tokens > 0);
        assert_eq!(
            model.common_output_representation_version(),
            Some(COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION)
        );
        assert!(model.common_output_generation_enabled());
        assert_ne!(
            model.common_input_encoder.as_ref().unwrap().embeddings,
            previous_common_embeddings,
            "byte fallback targets must train the persisted common byte embeddings"
        );

        let trained_mask = model
            .common_input_encoder
            .as_ref()
            .unwrap()
            .output_trained_bytes;
        assert!(trained_mask[0xee] && trained_mask[0x80]);
        let unseen_emoji_bytes = [0xf0, 0x9f, 0x99, 0x82];
        assert!(unseen_emoji_bytes.iter().all(|&byte| !trained_mask[byte]));
        train_online_turn(&mut model, "query", "Answer.", ROLE_CHAT)
            .expect("known-text updates must preserve generation eligibility");
        assert_eq!(
            model.common_output_representation_version(),
            Some(COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION)
        );
        assert_eq!(
            model
                .common_input_encoder
                .as_ref()
                .unwrap()
                .output_trained_bytes,
            trained_mask
        );

        let path = std::env::temp_dir().join(format!(
            "keimkern_online_byte_generation_{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&model, path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&path).unwrap()[..8], MAGIC8);
        let restored = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert!(restored.common_output_generation_enabled());
        assert_eq!(
            restored
                .common_input_encoder
                .as_ref()
                .unwrap()
                .output_trained_bytes,
            [false; 256],
            "v4 does not persist or depend on the v3 trained-byte mask"
        );
        assert_eq!(
            restored.common_output_generation_representation(),
            "checkpoint-native-bpe-v1+unrestricted-common-byte-fallback-v4"
        );
        let mut generation_state = restored.new_state(ROLE_CHAT);
        let generation_logits =
            step_generation_prompt(&restored, &mut generation_state, "prompt").unwrap();
        assert_eq!(generation_logits.len(), restored.cfg.vocab + 256);
        assert!(generation_logits[restored.cfg.vocab + 0xee].is_finite());
        for byte in 0..256 {
            assert!(
                generation_logits[restored.cfg.vocab + byte].is_finite(),
                "v4 must score byte {byte:#04x}, including bytes never supervised"
            );
        }
        let mut pending_bytes = Vec::new();
        let mut decoded = String::new();
        for byte in unseen_emoji_bytes {
            let token_id = restored.cfg.vocab + byte;
            let (piece, next_pending) =
                preview_generated_token(&restored, token_id, &pending_bytes).unwrap();
            assert!(piece.is_empty() || piece == "\u{1f642}");
            decoded.push_str(&piece);
            pending_bytes = next_pending;
            let byte_logits =
                step_generated_token(&restored, &mut generation_state, token_id, &[byte as u8])
                    .unwrap();
            assert_eq!(byte_logits.len(), restored.cfg.vocab + 256);
        }
        assert_eq!(decoded, "\u{1f642}");
        assert!(pending_bytes.is_empty());

        let mut generation_model = restored.clone();
        generation_model.params.fill(0.0);
        generation_model.ttt_hidden_state = None;
        generation_model.jepa_off = None;
        let hidden = generation_model.cfg.hidden;
        let byte_encoder = generation_model.common_input_encoder.as_mut().unwrap();
        byte_encoder.embeddings.fill(0.0);
        assert!(hidden >= 4);
        byte_encoder.embeddings[b'P' as usize * hidden] = 1.0;
        byte_encoder.embeddings[0xf0 * hidden] = 2.0;
        byte_encoder.embeddings[0xf0 * hidden + 1] = 1.0;
        byte_encoder.embeddings[0x9f * hidden + 1] = 1.0;
        byte_encoder.embeddings[0x9f * hidden + 2] = 1.0;
        byte_encoder.embeddings[0x99 * hidden + 2] = 3.0;
        byte_encoder.embeddings[0x99 * hidden + 3] = 3.0;
        byte_encoder.embeddings[0x82 * hidden + 3] = 7.0;
        let native_head = generation_model.head.clone();
        generation_model.params[native_head.b_off..native_head.b_off + generation_model.cfg.vocab]
            .fill(-100.0);
        assert_eq!(generate(&generation_model, ROLE_CHAT, "P", 4), "\u{1f642}");

        let params = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            max_tokens: 4,
            stop: Vec::new(),
            seed: 7,
        };
        let mut stream_state = generation_model.new_state(ROLE_CHAT);
        let mut streamed_pieces = Vec::new();
        let stream_report = generate_streaming(
            &generation_model,
            &mut stream_state,
            Some(ROLE_CHAT),
            "P",
            &params,
            |piece| {
                streamed_pieces.push(piece.to_string());
                true
            },
        );
        assert_eq!(stream_report.text, "\u{1f642}");
        assert_eq!(stream_report.tokens, 4);
        assert_eq!(streamed_pieces, vec!["\u{1f642}"]);

        let v3_model_path = path.with_file_name(format!(
            "keimkern_online_byte_generation_v3_{}.ckpt",
            std::process::id()
        ));
        let mut v3_model = model.clone();
        v3_model
            .common_input_encoder
            .as_mut()
            .unwrap()
            .output_representation_version = COMMON_OUTPUT_BYTE_GENERATION_VERSION;
        save_checkpoint(&v3_model, v3_model_path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&v3_model_path).unwrap()[..8], MAGIC7);
        let restored_v3 = load_checkpoint(v3_model_path.to_str().unwrap()).unwrap();
        assert_eq!(
            restored_v3
                .common_input_encoder
                .as_ref()
                .unwrap()
                .output_trained_bytes,
            trained_mask
        );
        let mut v3_state = restored_v3.new_state(ROLE_CHAT);
        let v3_logits = step_generation_prompt(&restored_v3, &mut v3_state, "prompt").unwrap();
        assert!(v3_logits[restored_v3.cfg.vocab + 0xee].is_finite());
        assert!(v3_logits[restored_v3.cfg.vocab + 0x81].is_infinite());

        let mut invalid_v7 = std::fs::read(&v3_model_path).unwrap();
        let output_version_offset = 8 + 112 + 8 + 8 + 8;
        invalid_v7[output_version_offset..output_version_offset + 8]
            .copy_from_slice(&COMMON_OUTPUT_BYTE_FALLBACK_VERSION.to_le_bytes());
        let invalid_path = path.with_file_name(format!(
            "keimkern_online_byte_generation_invalid_{}.ckpt",
            std::process::id()
        ));
        std::fs::write(&invalid_path, invalid_v7).unwrap();
        assert!(load_checkpoint(invalid_path.to_str().unwrap()).is_err());
        std::fs::remove_file(invalid_path).unwrap();
        std::fs::remove_file(v3_model_path).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn common_event_cache_preserves_identity_and_is_bounded() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut cache = CommonEventCache::new();
        let builds = AtomicUsize::new(0);
        let base = CommonEventCacheKey {
            representation_version: 1,
            mapping_version: 1,
            source_vocab_fingerprint: 0xabc,
            source_token_id: None,
            identity: vec![0, 0xff, 0x00, 0xc3],
        };
        let bytes_input = UniversalInputToken::TextBytes(vec![0xff, 0x00, 0xc3]);
        let events = cache.get_or_insert_with(base.clone(), || {
            builds.fetch_add(1, Ordering::SeqCst);
            common_input_events(&bytes_input)
        });
        assert_eq!(events, vec![(255, None), (0, None), (195, None)]);
        assert_eq!(
            cache.get_or_insert_with(base.clone(), || {
                builds.fetch_add(1, Ordering::SeqCst);
                Vec::new()
            }),
            events
        );
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "second lookup is a cache hit"
        );

        let special_control = UniversalInputToken::ModelSpecial(ModelSpecialToken {
            model_fingerprint: 0x1234,
            token_id: 17,
            kind: ModelSpecialKind::Control,
        });
        let special_eog = UniversalInputToken::ModelSpecial(ModelSpecialToken {
            model_fingerprint: 0x1234,
            token_id: 17,
            kind: ModelSpecialKind::EndOfGeneration,
        });
        let control_events = common_input_events(&special_control);
        let eog_events = common_input_events(&special_eog);
        assert_ne!(control_events, eog_events);
        assert_eq!(control_events[0], (512, None));
        assert_eq!(eog_events[0], (513, None));
        let opaque = UniversalInputToken::ModelToken(ModelTokenIdentity {
            model_fingerprint: 0x9876,
            token_id: 99,
            raw_bytes: vec![0xff, 0x00, 0x80],
        });
        let opaque_events = common_input_events(&opaque);
        assert_eq!(opaque_events[13..15], [(511, None), (256, None)]);
        assert_eq!(opaque_events[15], (384, None));
        assert_eq!(opaque_events[16], (516, None));

        let version_two = CommonEventCacheKey {
            representation_version: 2,
            ..base.clone()
        };
        let other_tokenizer = CommonEventCacheKey {
            source_vocab_fingerprint: 0xabd,
            ..base.clone()
        };
        let other_token_id = CommonEventCacheKey {
            source_token_id: Some(18),
            ..base.clone()
        };
        assert_ne!(base, version_two);
        assert_ne!(base, other_tokenizer);
        assert_ne!(base, other_token_id);
        for index in 0..COMMON_EVENT_CACHE_MAX_ENTRIES + 1 {
            let key = CommonEventCacheKey {
                identity: vec![0; 800],
                source_token_id: Some(index as u32),
                ..base.clone()
            };
            cache.get_or_insert_with(key, || vec![(1, None); 40]);
        }
        assert!(cache.entries.len() <= COMMON_EVENT_CACHE_MAX_ENTRIES);
        assert!(cache.bytes <= COMMON_EVENT_CACHE_MAX_BYTES);
        assert!(cache.entries.iter().all(|(_, _, cost)| *cost > 0));
        let retained_key = CommonEventCacheKey {
            identity: vec![0; 800],
            source_token_id: Some(COMMON_EVENT_CACHE_MAX_ENTRIES as u32),
            ..base.clone()
        };
        let retained_miss = AtomicUsize::new(0);
        assert_eq!(
            cache.get_or_insert_with(retained_key, || {
                retained_miss.fetch_add(1, Ordering::SeqCst);
                Vec::new()
            }),
            vec![(1, None); 40]
        );
        assert_eq!(retained_miss.load(Ordering::SeqCst), 0);
        let evicted_key = CommonEventCacheKey {
            identity: vec![0; 800],
            source_token_id: Some(0),
            ..base.clone()
        };
        let evicted_miss = AtomicUsize::new(0);
        cache.get_or_insert_with(evicted_key, || {
            evicted_miss.fetch_add(1, Ordering::SeqCst);
            vec![(3, None)]
        });
        assert_eq!(evicted_miss.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn online_turn_transaction_publishes_checkpoint_before_live_weights() {
        let mut model = small_model();
        let path = std::env::temp_dir().join(format!(
            "keimkern_online_transaction_{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&model, path.to_str().unwrap()).unwrap();
        let baseline = model.params.clone();
        let stale_stage = path.parent().unwrap().join(format!(
            ".{}.candidate-{}-stale.tmp",
            path.file_name().unwrap().to_string_lossy(),
            std::process::id()
        ));
        std::fs::write(&stale_stage, b"obsolete candidate").unwrap();
        let (report, bytes) = train_online_turn_and_save(
            &mut model,
            "Which option follows the constraints?",
            "Choose the second option.",
            ROLE_CHAT,
            path.to_str().unwrap(),
        )
        .unwrap();
        assert!(report.tokens > 0);
        assert!(bytes > 0);
        assert_ne!(model.params, baseline);
        assert!(
            !stale_stage.exists(),
            "obsolete per-message stage survived publication"
        );
        let persisted = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(
            serialize_checkpoint(&persisted),
            serialize_checkpoint(&model)
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn online_turn_checkpoint_failure_rolls_back_memory_and_preserves_valid_model() {
        let mut model = small_model();
        let path = std::env::temp_dir().join(format!(
            "keimkern_online_rollback_{}.ckpt",
            std::process::id()
        ));
        save_checkpoint(&model, path.to_str().unwrap()).unwrap();
        let baseline = serialize_checkpoint(&model);
        let impossible_child = path.join("child.ckpt");
        let result = train_online_turn_and_save(
            &mut model,
            "What is the correct choice?",
            "The correct choice is A.",
            ROLE_CHAT,
            impossible_child.to_str().unwrap(),
        );
        assert!(result.is_err());
        assert_eq!(serialize_checkpoint(&model), baseline);
        let persisted = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(serialize_checkpoint(&persisted), baseline);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn online_stage_cleanup_removes_only_matching_candidate_temp_files() {
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "keimkern_stage_cleanup_{}_{}",
            std::process::id(),
            nonce
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let matching_stage = directory.join(".active.ckpt.candidate-123-4.tmp");
        let other_stage = directory.join(".other.ckpt.candidate-123-4.tmp");
        let named_checkpoint = directory.join("active.ckpt.old");
        std::fs::write(&matching_stage, b"candidate").unwrap();
        std::fs::write(&other_stage, b"unrelated candidate").unwrap();
        std::fs::write(&named_checkpoint, b"named checkpoint").unwrap();

        prune_stale_online_stage_artifacts_older_than(
            &directory,
            std::ffi::OsStr::new("active.ckpt"),
            Duration::ZERO,
        );

        assert!(!matching_stage.exists());
        assert!(other_stage.exists());
        assert!(named_checkpoint.exists());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn online_success_cleanup_removes_this_process_candidates_only() {
        let directory = std::env::temp_dir().join(format!(
            "keimkern_process_stage_cleanup_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let process_id = std::process::id();
        let matching_stage = directory.join(format!(".active.ckpt.candidate-{process_id}-7.tmp"));
        let another_process_stage = directory.join(format!(
            ".active.ckpt.candidate-{}-8.tmp",
            process_id.saturating_add(1)
        ));
        let other_checkpoint_stage =
            directory.join(format!(".other.ckpt.candidate-{process_id}-9.tmp"));
        let named_checkpoint = directory.join("active.ckpt.old");
        for path in [
            &matching_stage,
            &another_process_stage,
            &other_checkpoint_stage,
            &named_checkpoint,
        ] {
            std::fs::write(path, b"fixture").unwrap();
        }

        remove_process_online_stage_artifacts(
            &directory,
            std::ffi::OsStr::new("active.ckpt"),
            process_id,
        );

        assert!(!matching_stage.exists());
        assert!(another_process_stage.exists());
        assert!(other_checkpoint_stage.exists());
        assert!(named_checkpoint.exists());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn online_turn_gradients_reach_liv_state_matrix_and_gated_delta() {
        let model = small_model();
        let mut model = model;
        model.enable_common_input_v1(2, 0.03).unwrap();
        let example = online_turn_example(
            &model,
            "Which option satisfies the supplied conditions?",
            "Choose the most suitable answer.",
            ROLE_CHAT,
        )
        .unwrap();
        let basis = model.basis_cache();
        let mats = model.materialize_role_mats(&basis);
        let batch = batch_grad(&model, &mats, &basis, &[example], None, 0.0, false);
        let has_nonzero_gradient = |start: usize, end: usize| {
            batch.grad[start..end]
                .iter()
                .any(|gradient| gradient.is_finite() && gradient.abs() > 1.0e-10)
        };

        let conv_end = model.conv_off + model.cfg.hidden * model.cfg.conv_width;
        assert!(
            has_nonzero_gradient(model.conv_off, conv_end),
            "LIV convolution parameters received no online gradient"
        );

        let specs = model.all_specs();
        let group_has_gradient = |first_spec: usize| {
            let start = specs[first_spec].w_off;
            let last = &specs[first_spec + 3];
            let end = last.b_off + last.rows;
            has_nonzero_gradient(start, end)
        };
        assert!(
            group_has_gradient(0),
            "State Matrix projection parameters received no online gradient"
        );
        assert!(
            group_has_gradient(8),
            "Gated-DeltaNet projection parameters received no online gradient"
        );
    }

    #[test]
    fn failed_checkpoint_publication_preserves_existing_destination() {
        let root = std::env::temp_dir().join(format!(
            "keimkern_atomic_failure_{}_{}",
            std::process::id(),
            AtomicU64::new(0).fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let destination = root.join("blocked.ckpt");
        std::fs::create_dir(&destination).unwrap();
        let marker = destination.join("preserve.txt");
        std::fs::write(&marker, b"existing data").unwrap();

        let result = save_checkpoint(&small_model(), destination.to_str().unwrap());
        assert!(result.is_err());
        assert_eq!(std::fs::read(&marker).unwrap(), b"existing data");
        assert!(std::fs::read_dir(&root).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn training_reduces_loss() {
        let mut model = small_model();
        model.cfg.hidden = 32;
        let tok = model.tokenizer.clone().unwrap();
        let mut cfg = model.cfg.clone();
        cfg.vocab = tok.vocabulary().len();
        model = KeimModel::new(cfg);
        model.tokenizer = Some(tok.clone());
        let tasks = gen_tasks(400, false, 1234);
        let pool: Vec<Example> = tasks.iter().map(|t| t.example(&tok)).collect();
        let (before, _) = eval_loss(&model, &pool[..50]);
        train(&mut model, &pool, 30, 16, 3e-3, 5, 0);
        let (after, _) = eval_loss(&model, &pool[..50]);
        assert!(after < before - 0.3, "loss {before} -> {after}");
    }

    #[test]
    fn fit_projection_reduces_mse() {
        let mut model = small_model();
        let shapes = model.projection_shapes();
        let (_, rows, cols) = shapes.iter().find(|(n, _, _)| n == "sm.q").unwrap().clone();
        let mut rng = Rng::new(9);
        let target: Vec<f32> = (0..rows * cols).map(|_| rng.gauss() * 0.1).collect();
        let (before, after) = model.fit_projection("sm.q", &target, 8).unwrap();
        assert!(after < before * 0.8, "fit MSE {before} -> {after}");
    }

    #[test]
    fn alpha_hyper_identity_at_init_and_checkpoint() {
        // Zero-init W2/b2 => gamma=1,beta=0: enabling alpha-hyper must not
        // change behavior at init vs gate-only conditioning, same seed.
        let base = small_model();
        let tok = base.tokenizer.clone().unwrap();
        let mut cfg = base.cfg.clone();
        cfg.alpha_hyper_rank = 8;
        let mut hyper = KeimModel::new(cfg);
        hyper.tokenizer = Some(tok.clone());
        // Alpha-hyper parameters are inserted before JEPA in the flat vector.
        let base_jepa_off = base.jepa_off.unwrap();
        let hyper_jepa_off = hyper.jepa_off.unwrap();
        hyper.params[..base_jepa_off].copy_from_slice(&base.params[..base_jepa_off]);
        hyper.params[hyper_jepa_off..].copy_from_slice(&base.params[base_jepa_off..]);
        for role in 0..4 {
            for (g, b) in hyper.alpha_gates(role) {
                assert_eq!((g, b), (1.0, 0.0));
            }
        }
        assert!(hyper.alpha_hyper_bytes() > 0);
        assert_eq!(
            hyper.learned_bytes() - base.learned_bytes(),
            hyper.alpha_hyper_bytes()
        );
        let tasks = gen_tasks(20, false, 5);
        let pool: Vec<Example> = tasks.iter().map(|t| t.example(&tok)).collect();
        let (l0, _) = eval_loss(&base, &pool);
        let (l1, _) = eval_loss(&hyper, &pool);
        assert!((l0 - l1).abs() < 1e-6, "identity init loss {l0} vs {l1}");
        // Joint v5 checkpoint round-trip preserves rank + params.
        let path = std::env::temp_dir().join("keimkern_alpha_hyper.ckpt");
        save_checkpoint(&hyper, path.to_str().unwrap()).unwrap();
        assert_eq!(&std::fs::read(&path).unwrap()[..8], b"KEIMKRN5");
        let loaded = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(loaded.cfg.alpha_hyper_rank, 8);
        assert_eq!(loaded.params, hyper.params);
        let path0 = std::env::temp_dir().join("keimkern_legacy.ckpt");
        save_checkpoint(&base, path0.to_str().unwrap()).unwrap();
        let loaded0 = load_checkpoint(path0.to_str().unwrap()).unwrap();
        assert_eq!(loaded0.cfg.alpha_hyper_rank, 0);
        assert_eq!(loaded0.params, base.params);
    }
    #[test]
    fn alpha_hyper_gradient_check() {
        let mut model = small_model();
        let tok = model.tokenizer.clone().unwrap();
        let shared_params = model.params.clone();
        let shared_jepa_off = model.jepa_off.unwrap();
        let mut cfg = model.cfg.clone();
        cfg.alpha_hyper_rank = 4;
        model = KeimModel::new(cfg);
        let model_jepa_off = model.jepa_off.unwrap();
        model.params[..shared_jepa_off].copy_from_slice(&shared_params[..shared_jepa_off]);
        model.params[model_jepa_off..].copy_from_slice(&shared_params[shared_jepa_off..]);
        model.tokenizer = Some(tok.clone());
        // Perturb generator off zero so all paths carry gradient.
        let mut rng = Rng::new(7);
        let alpha_params_end = model.alpha_hyper_off + alpha_hyper_param_count(&model.cfg);
        for i in model.alpha_hyper_off..alpha_params_end {
            model.params[i] += rng.gauss() * 0.2;
        }
        let tasks = gen_tasks(6, false, 11);
        let examples: Vec<Example> = tasks
            .iter()
            .map(|t| {
                let mut ex = t.example(&tok);
                ex.tokens.truncate(2);
                ex.mask.truncate(2);
                ex.mask[1] = true;
                ex
            })
            .collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = specs.iter().map(|sp| model.materialize_train(sp)).collect();
        let bg = batch_grad(
            &model,
            &mats,
            &model.basis_cache(),
            &examples,
            None,
            0.0,
            false,
        );
        let loss_of = |m: &KeimModel| -> f64 {
            let (l, n) = eval_loss(m, &examples);
            l * n as f64
        };
        assert!(
            (bg.loss - loss_of(&model)).abs() < 0.05,
            "alpha-hyper train/infer parity {} vs {}",
            bg.loss,
            loss_of(&model)
        );
        // Check generator + role-latent gradients numerically.
        let eps = 1e-3f32;
        let mut checked = 0;
        let idxs: Vec<usize> = (model.alpha_hyper_off..alpha_params_end)
            .step_by(37)
            .chain(
                (model.role_off..model.role_off + model.cfg.roles * model.cfg.role_dim).step_by(3),
            )
            .collect();
        for i in idxs {
            let orig = model.params[i];
            model.params[i] = orig + eps;
            let lp = loss_of(&model);
            model.params[i] = orig - eps;
            let lm = loss_of(&model);
            model.params[i] = orig;
            let numeric = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let analytic = bg.grad[i];
            if numeric.abs() + analytic.abs() > 1e-3 {
                let rel = (numeric - analytic).abs() / (numeric.abs() + analytic.abs());
                assert!(
                    rel < 0.08 || (numeric - analytic).abs() < 2e-3,
                    "alpha param {i}: numeric {numeric} analytic {analytic}"
                );
                checked += 1;
            }
        }
        assert!(checked >= 5, "only {checked} alpha grads checked");
    }

    #[test]
    fn dedup_teacher_records_majority_wins() {
        let (kept, dropped) = dedup_teacher_records(vec![
            ("a".into(), "p".into(), "4".into()),
            ("b".into(), "p".into(), "4".into()),
            ("c".into(), "p".into(), "5".into()),
            ("a".into(), "q".into(), "x".into()),
        ]);
        assert_eq!(kept.len(), 3);
        assert_eq!(dropped, 1);
    }

    #[test]
    fn multi_teacher_distillation_tracks_per_teacher() {
        let mut model = small_model();
        let tok = model.tokenizer.clone().unwrap();
        let tasks = gen_tasks(600, false, 2024);
        let mk = |name: &str, fams: &[&str]| {
            let recs: Vec<(Example, SoftTargets)> = tasks
                .iter()
                .filter(|t| fams.contains(&t.family))
                .map(|t| (t.example(&tok), Vec::new()))
                .collect();
            let held: Vec<Example> = recs.iter().take(10).map(|(e, _)| e.clone()).collect();
            TeacherSpec {
                name: name.into(),
                source_type: "teacher-jsonl".into(),
                weight: 1.0,
                records: recs,
                heldout: held,
            }
        };
        let teachers = vec![
            mk("a", &["arithmetic", "recall"]),
            mk("b", &["code_patch", "tool_call"]),
        ];
        let rep = train_multi_distill(&mut model, &teachers, 1.0, 30, 16, 3e-3, 5, 0);
        assert_eq!(rep.per_teacher.len(), 2);
        for (_, before, after) in &rep.per_teacher {
            assert!(after < before, "teacher held-out {before} -> {after}");
        }
    }

    #[test]
    fn distillation_reduces_heldout_loss() {
        let mut model = small_model();
        let tok = model.tokenizer.clone().unwrap();
        let mut cfg = model.cfg.clone();
        cfg.vocab = tok.vocabulary().len();
        model = KeimModel::new(cfg);
        model.tokenizer = Some(tok.clone());
        let tasks = gen_tasks(400, false, 4321);
        let pool: Vec<(Example, SoftTargets)> = tasks
            .iter()
            .map(|t| {
                let ex = t.example(&tok);
                // Teacher top-k: gold token with prob 0.9 (synthetic teacher).
                let soft: SoftTargets = (0..ex.tokens.len().saturating_sub(1))
                    .filter(|t| ex.mask.get(t + 1).copied().unwrap_or(false))
                    .map(|t| (t, vec![(ex.tokens[t + 1] as usize, 0.9f32)]))
                    .collect();
                (ex, soft)
            })
            .collect();
        let held: Vec<Example> = pool[..50].iter().map(|(e, _)| e.clone()).collect();
        let (before, _) = eval_loss(&model, &held);
        train_distill(&mut model, &pool, 1.0, 30, 16, 3e-3, 5, 0);
        let (after, _) = eval_loss(&model, &held);
        assert!(after < before - 0.3, "distill loss {before} -> {after}");
    }
}

/// Held-out loss via parallel training-forward (same math, verified by
/// gradient-check parity test); much faster than per-token inference stepping.
pub fn eval_loss_fast(model: &KeimModel, examples: &[Example]) -> (f64, usize) {
    let specs = model.all_specs();
    let basis = model.basis_cache();
    let mats: Vec<Vec<f32>> = model.materialize_role_mats(&basis);
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(4);
    let chunk = (examples.len() + threads - 1) / threads.max(1);
    let results: Vec<BatchGrad> = std::thread::scope(|scope| {
        let handles: Vec<_> = examples
            .chunks(chunk.max(1))
            .map(|part| scope.spawn(|| batch_grad(model, &mats, &basis, part, None, 0.0, false)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let loss: f64 = results.iter().map(|r| r.loss).sum();
    let tokens: usize = results.iter().map(|r| r.tokens).sum();
    (
        if tokens > 0 {
            loss / tokens as f64
        } else {
            f64::NAN
        },
        tokens,
    )
}

/// Exact-match greedy eval, parallel across tasks. Returns per-family
/// (correct,total) plus sample (family,prompt_tail,expected,got) rows.
pub fn eval_tasks_exact(
    model: &KeimModel,
    tasks: &[Task],
    samples: usize,
) -> (
    Vec<(String, usize, usize)>,
    Vec<(String, String, String, String)>,
) {
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(4);
    let chunk = (tasks.len() + threads - 1) / threads.max(1);
    let results: Vec<Vec<(String, bool, String)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = tasks
            .chunks(chunk.max(1))
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|t| {
                            let out = generate(model, t.role, &t.prompt, 90);
                            (t.family.to_string(), out.trim() == t.answer.trim(), out)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let flat: Vec<_> = results.into_iter().flatten().collect();
    let mut byfam: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for (fam, ok, _) in &flat {
        let e = byfam.entry(fam.clone()).or_default();
        e.1 += 1;
        if *ok {
            e.0 += 1;
        }
    }
    let sample_rows = tasks
        .iter()
        .zip(flat.iter())
        .take(samples)
        .map(|(t, (_, _, got))| {
            (
                t.family.to_string(),
                t.prompt[t.prompt.len().saturating_sub(70)..].to_string(),
                t.answer.clone(),
                got.clone(),
            )
        })
        .collect();
    (
        byfam
            .into_iter()
            .map(|(f, (ok, tot))| (f, ok, tot))
            .collect(),
        sample_rows,
    )
}
