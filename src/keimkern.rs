//! KeimKern core: trainable Procedurally Generated Seed AI (BPE token-level).
//!
//! KeimKern is BPE token-level (existing `crate::tokenizer::BpeTokenizer`,
//! merges learned from training data only, case/punctuation preserved).
//! Byte-level/no-tokenizer is Orion, a different project — not this design.
//!
//! Hierarchy (Stanley's design): the procedural seed core is the core; Chimera
//! recurrence layers live *inside* it. The Chimera stack in this core is the
//! full six-component stack, heterogeneously scheduled across effective
//! (looped) layers: State Matrix (Mamba-inspired, project-defined), LIV
//! convolution (LFM2-style), TTT-E2E Hidden State (RWKV-7-inspired
//! fast-weight matrix, prediction-error rank-one update), ROSA recurrence
//! (RWKV-8-inspired 1-bit suffix routes), Gated DeltaNet (gated delta-rule
//! matrix state, q/k normalization), and SuLoRA (routed subspace residual,
//! shared seeded basis). All are bounded/project-defined versions; no
//! canonical-parity claim. Matrix states are head-split and counted in
//! state_bytes_per_agent(). State carry across tokens is stop-gradient
//! (truncated BPTT through the fast-state update is not claimed); gradients
//! flow through each step's q/k/v/gate/eta/route-embedding paths. Every projection is parameterized as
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

use crate::tokenizer::BpeTokenizer;
use std::time::Instant;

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
    if r == 0 || cfg.dense { return 0; }
    let outs = 2 * ALPHA_SPECS * cfg.basis_k;
    cfg.role_dim * r + r + r * outs + outs
}

pub fn solve_linear(mut ata: Vec<Vec<f64>>, atw: Vec<f64>) -> Vec<f64> {
    let k = atw.len();
    let mut m: Vec<Vec<f64>> = (0..k).map(|a| { let mut r=ata[a].clone(); r.push(atw[a]); r }).collect();
    let _ = &mut ata;
    for col in 0..k {
        let piv=(col..k).max_by(|&a,&b| m[a][col].abs().partial_cmp(&m[b][col].abs()).unwrap()).unwrap();
        m.swap(col,piv);
        let d=m[col][col]; if d.abs()<1e-12 { continue; }
        for j in col..=k { m[col][j]/=d; }
        for row in 0..k { if row!=col { let f=m[row][col]; for j in col..=k { m[row][j]-=f*m[col][j]; } } }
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

#[derive(Clone, Debug)]
struct CompSpec {
    q: MatSpec,
    k: MatSpec,
    v: MatSpec,
    gate: MatSpec, // 2 rows: decay, write/beta
}

pub struct KeimModel {
    pub cfg: KeimConfig,
    pub tokenizer: Option<BpeTokenizer>,
    pub params: Vec<f32>,
    comps: Vec<CompSpec>, // StateMatrix, TTT, GatedDeltaNet
    router: MatSpec,      // SuLoRA router: SULORA_EXPERTS x hidden
    head: MatSpec,
    conv_off: usize,
    norm_off: usize,
    rosa_off: usize,   // ROSA_CHANNELS*ROSA_PATTERNS*ROSA_CODE_DIM codes
    sulora_off: usize, // SULORA_EXPERTS*SULORA_DIM expert scales
    comp_scale_off: usize, // 4 residual scales
    eta_off: usize,    // TTT eta raw (trainable bounded eta)
    emb_off: usize,
    emb_scale_off: usize,
    role_off: usize,
    hyper_off: usize,
    iter_off: usize,
    alpha_hyper_off: usize,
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
        let h = cfg.hidden;
        let mut lay = Layout { next: 0 };
        let mut logical = 0usize;
        let mut mk = |lay: &mut Layout, rows: usize, cols: usize, salt: u64, gain: f32| {
            let spec = MatSpec {
                rows,
                cols,
                seed: cfg.seed ^ salt,
                gain,
                w_off: lay.take(if cfg.dense { rows * cols } else { rows * cfg.basis_k }),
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
            logical_weights: logical,
        };
        model.init_params();
        model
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
    }
    pub fn learned_bytes(&self) -> usize {
        self.params.len() * 4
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
    /// Per-agent recurrent state bytes (matrix states + conv/ROSA history).
    /// Weights are shared across agents; this is the per-sub-agent cost.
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
            .map(|o| b[o] + (0..cfg.role_dim).map(|d| latent[d] * w[d * outs + o]).sum::<f32>())
            .collect();
        (0..self.effective_layers())
            .map(|e| {
                let l = e % cfg.layers;
                let iter = e / cfg.layers;
                let gate = raw[2 * l] + self.params[self.iter_off + iter * outs + 2 * l];
                let scale_raw = raw[2 * l + 1] + self.params[self.iter_off + iter * outs + 2 * l + 1];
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
        if r == 0 || cfg.dense { return Vec::new(); }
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
    fn matvec_infer(&self, spec_idx: usize, spec: &MatSpec, gates: &[(f32, f32)], x: &[f32], out: &mut [f32]) {
        let cfg = &self.cfg;
        if cfg.dense {
            for r in 0..spec.rows {
                let row = &self.params[spec.w_off + r * spec.cols..][..spec.cols];
                out[r] = self.params[spec.b_off + r]
                    + row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
            }
            return;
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
        self.all_specs().iter().map(|spec| {
            if cfg.dense { return Vec::new(); }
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
        }).collect()
    }
    fn materialize_cached(&self, spec: &MatSpec, basis: &[i8]) -> Vec<f32> {
        self.materialize_cached_gated(0, spec, basis, &[])
    }
    fn materialize_cached_gated(&self, spec_idx: usize, spec: &MatSpec, basis: &[i8], gates: &[(f32, f32)]) -> Vec<f32> {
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
                    acc += alpha
                        * basis[k * spec.rows * spec.cols + r * spec.cols + c] as f32;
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
            return specs.iter().enumerate()
                .map(|(i, sp)| self.materialize_cached(sp, &basis[i])).collect();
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
        let names = ["sm.q","sm.k","sm.v","sm.gate","ttt.q","ttt.k","ttt.v","ttt.gate",
                     "gdn.q","gdn.k","gdn.v","gdn.gate","sulora.router","head"];
        self.all_specs().iter().zip(names.iter())
            .map(|(s, n)| (n.to_string(), s.rows, s.cols)).collect()
    }
    pub fn projection_matrix(&self, name: &str) -> Option<Vec<f32>> {
        let idx = self.projection_shapes().iter().position(|(n, _, _)| n == name)?;
        Some(self.materialize_train(&self.all_specs()[idx]))
    }
    /// Middle path: fit alpha/U/V directly to a target matrix (alternating
    /// least squares per projection). Returns (mse_before, mse_after).
    pub fn fit_projection(&mut self, name: &str, target: &[f32], iters: usize) -> Result<(f64, f64), String> {
        if self.cfg.dense { return Err("fit_projection requires procedural model".into()); }
        let shapes = self.projection_shapes();
        let idx = shapes.iter().position(|(n, _, _)| n == name)
            .ok_or_else(|| format!("unknown projection {name}"))?;
        let spec = self.all_specs()[idx].clone();
        if target.len() != spec.rows * spec.cols {
            return Err(format!("{name}: target {} values, need {}x{}", target.len(), spec.rows, spec.cols));
        }
        let (rows, cols, k_basis, rank) = (spec.rows, spec.cols, self.cfg.basis_k, self.cfg.rank);
        let mse = |m: &KeimModel| -> f64 {
            let w = m.materialize_train(&spec);
            w.iter().zip(target.iter()).map(|(a,b)| (*a-*b) as f64 * (*a-*b) as f64).sum::<f64>() / target.len() as f64
        };
        let before = mse(self);
        // Basis matrices per k: B_k[r][c]
        let basis: Vec<Vec<f32>> = (0..k_basis).map(|k| {
            (0..rows*cols).map(|i| basis_trit(spec.seed, k, i/cols, i%cols)).collect()
        }).collect();
        for _ in 0..iters.max(1) {
            // alpha per row: LS on residual target - U V^T
            let u: Vec<f32> = self.params[spec.u_off..spec.u_off+rows*rank].to_vec();
            let v: Vec<f32> = self.params[spec.v_off..spec.v_off+cols*rank].to_vec();
            for r in 0..rows {
                let mut ata = vec![vec![0.0f64;k_basis];k_basis];
                let mut atw = vec![0.0f64;k_basis];
                for c in 0..cols {
                    let mut resid = target[r*cols+c];
                    for j in 0..rank { resid -= u[r*rank+j]*v[c*rank+j]; }
                    for a in 0..k_basis {
                        atw[a] += basis[a][r*cols+c] as f64 * resid as f64;
                        for b in 0..k_basis {
                            ata[a][b] += basis[a][r*cols+c] as f64 * basis[b][r*cols+c] as f64;
                        }
                    }
                }
                for a in 0..k_basis { ata[a][a] += 1e-6; }
                let sol = solve_linear(ata, atw);
                for a in 0..k_basis { self.params[spec.w_off + r*k_basis + a] = sol[a] as f32; }
            }
            // U per row: LS on residual target - alpha basis, regressors V
            let w_alpha = self.materialize_train(&spec); // includes old UV; subtract below via alpha-only recompute
            let mut alpha_mat = vec![0.0f32; rows*cols];
            for r in 0..rows { for c in 0..cols {
                let mut acc=0.0;
                for k in 0..k_basis { acc += self.params[spec.w_off+r*k_basis+k]*basis[k][r*cols+c]; }
                alpha_mat[r*cols+c]=acc;
            }}
            let _ = w_alpha;
            for r in 0..rows {
                let mut ata = vec![vec![0.0f64;rank];rank];
                let mut atw = vec![0.0f64;rank];
                for c in 0..cols {
                    let resid = target[r*cols+c]-alpha_mat[r*cols+c];
                    for a in 0..rank {
                        atw[a] += v[c*rank+a] as f64 * resid as f64;
                        for b in 0..rank { ata[a][b] += v[c*rank+a] as f64 * v[c*rank+b] as f64; }
                    }
                }
                for a in 0..rank { ata[a][a] += 1e-6; }
                let sol = solve_linear(ata, atw);
                for a in 0..rank { self.params[spec.u_off + r*rank + a] = sol[a] as f32; }
            }
            // V per col: regressors U
            let u2: Vec<f32> = self.params[spec.u_off..spec.u_off+rows*rank].to_vec();
            for c in 0..cols {
                let mut ata = vec![vec![0.0f64;rank];rank];
                let mut atw = vec![0.0f64;rank];
                for r in 0..rows {
                    let resid = target[r*cols+c]-alpha_mat[r*cols+c];
                    for a in 0..rank {
                        atw[a] += u2[r*rank+a] as f64 * resid as f64;
                        for b in 0..rank { ata[a][b] += u2[r*rank+a] as f64 * u2[r*rank+b] as f64; }
                    }
                }
                for a in 0..rank { ata[a][a] += 1e-6; }
                let sol = solve_linear(ata, atw);
                for a in 0..rank { self.params[spec.v_off + c*rank + a] = sol[a] as f32; }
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
pub struct KeimState {
    /// Head-split matrix fast-state per effective layer (empty for ROSA layer).
    mat: Vec<Vec<f32>>,
    conv_hist: Vec<Vec<Vec<f32>>>,
    rosa_hist: Vec<Vec<u16>>, // sign masks of recent inputs (first 16 channels)
    cond: Vec<(f32, f32)>,
    alpha_gates: Vec<(f32, f32)>,
}

impl KeimState {
    /// Serialize the full Chimera recurrence (matrix fast-state,
    /// LIV conv history, ROSA masks, conditioning, alpha gates) so a
    /// session can persist / transfer between pseudo-AI and generated
    /// tiers under one API model id (docs/session-state.md).
    /// Format KEIMST1: magic, cfg fingerprint (seed/hidden/layers/
    /// loops/heads/conv_width), then length-prefixed f32/u16 vecs.
    pub fn to_bytes(&self, model: &KeimModel) -> Vec<u8> {
        let cfg = &model.cfg;
        let mut out = Vec::new();
        out.extend_from_slice(b"KEIMST1\0");
        for v in [cfg.seed, cfg.hidden as u64, cfg.layers as u64,
                  cfg.loops as u64, cfg.heads as u64, cfg.conv_width as u64] {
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
        let gates: Vec<f32> = self.alpha_gates.iter()
            .flat_map(|&(a, b)| [a, b]).collect();
        put_f32s(&mut out, &gates);
        out
    }

    /// Restore a serialized Chimera state; refuses cfg mismatch,
    /// truncation, trailing bytes, and non-finite values (fail closed:
    /// a corrupt session restarts fresh, never half-applies).
    pub fn from_bytes(model: &KeimModel, buf: &[u8]) -> Result<KeimState, String> {
        struct Rd<'a> { buf: &'a [u8], pos: usize }
        impl Rd<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                let end = self.pos.checked_add(n)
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
        if rd.take(8)? != b"KEIMST1\0" {
            return Err("keimstate bad magic".into());
        }
        let fp = [cfg.seed, cfg.hidden as u64, cfg.layers as u64,
                  cfg.loops as u64, cfg.heads as u64, cfg.conv_width as u64];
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
            let want = if component_of(e) == COMP_ROSA_SULORA { 0 } else { mat_cap };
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
        if rd.pos != buf.len() {
            return Err("keimstate trailing bytes".into());
        }
        Ok(KeimState { mat, conv_hist, rosa_hist, cond, alpha_gates })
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
        }
    }

    /// Step text through an existing Chimera state without generating:
    /// pseudo-AI turns absorb into the same recurrence the generator
    /// later inherits (shared session state, docs/session-state.md).
    /// Returns tokens absorbed. No-op (0) without a tokenizer.
    pub fn absorb_text(&self, st: &mut KeimState, text: &str) -> usize {
        let Some(tok) = self.tokenizer.as_ref() else { return 0 };
        let ids = tok.encode(text);
        for &t in &ids {
            self.step(st, t);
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
                            * basis_trit(cfg.seed ^ 0x205a, (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM + m, 0, c);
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
                    .map(|ex| cache.router_w[ex] * self.params[self.sulora_off + ex * SULORA_DIM + m])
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
                for x in q.iter_mut() { *x /= qn; }
                for x in k.iter_mut() { *x /= kn; }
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
                    s_new[s_off + i * dh + j] =
                        decay * s_prev[s_off + i * dh + j] + update;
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

    /// One embedding vector in (text or encoder-free media projection,
    /// see core_multimodal), next-token logits out. Same Chimera path.
    pub fn step_embedding(&self, st: &mut KeimState, emb_in: &[f32]) -> Vec<f32> {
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
            let mut inp = vec![0.0; h];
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
                inp[c] = acc;
            }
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
                let delta = new_x.iter().zip(x_in.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                x = new_x;
                if delta < cfg.halt_threshold {
                    break;
                }
                continue;
            }
            x = new_x;
        }
        let mut logits = vec![0.0; cfg.vocab];
        self.matvec_infer(ALPHA_SPECS - 1, &self.head, &st.alpha_gates, &x, &mut logits);
        logits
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
        if y[r] == 0.0 { continue; }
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
}

struct StepCache {
    comps: Vec<CompCache>,
}

fn conditioning_raw(model: &KeimModel, role: usize) -> Vec<f32> {
    let cfg = &model.cfg;
    let latent = &model.params[model.role_off + role * cfg.role_dim..][..cfg.role_dim];
    let outs = 2 * cfg.layers;
    let w = &model.params[model.hyper_off..][..cfg.role_dim * outs];
    let b = &model.params[model.hyper_off + cfg.role_dim * outs..][..outs];
    (0..outs)
        .map(|o| b[o] + (0..cfg.role_dim).map(|d| latent[d] * w[d * outs + o]).sum::<f32>())
        .collect()
}

struct BatchGrad {
    loss: f64,
    tokens: usize,
    examples: usize,
    grad: Vec<f32>,
}

/// Forward+backward over a slice of examples. Training materializes combined
/// matrices once per batch (shared, read-only); inference never does.
/// Matrix fast-state carry across tokens is stop-gradient (truncated):
/// gradients flow through each step's update/readout, not through S history.
pub type SoftTargets = Vec<(usize, Vec<(usize, f32)>)>;
fn batch_grad(model: &KeimModel, mats: &[Vec<f32>], basis: &[Vec<i8>], examples: &[Example], soft: Option<&[SoftTargets]>, kl_weight: f32) -> BatchGrad {
    let cfg = &model.cfg;
    let h = cfg.hidden;
    let dh = model.d_head();
    let specs = model.all_specs();
    let mut grad = vec![0.0f32; model.params.len()];
    // Alpha-hypernetwork: per-role materialized matrices + per-role dW,
    // converted back through gates after the example loop. Off = legacy.
    let alpha_on = cfg.alpha_hyper_rank > 0 && !cfg.dense;
    let nrole = if alpha_on { cfg.roles.max(1) } else { 1 };
    let gates_by_role: Vec<Vec<(f32, f32)>> =
        (0..nrole).map(|r| if alpha_on { model.alpha_gates(r) } else { Vec::new() }).collect();
    let role_mats: Vec<Vec<Vec<f32>>> = if alpha_on {
        if mats.len() == nrole * specs.len() {
            // Caller pre-materialized role-major matrices once per step.
            (0..nrole).map(|r| mats[r * specs.len()..(r + 1) * specs.len()].to_vec()).collect()
        } else {
            (0..nrole).map(|r| specs.iter().enumerate()
                .map(|(i, sp)| model.materialize_cached_gated(i, sp, &basis[i], &gates_by_role[r]))
                .collect()).collect()
        }
    } else { Vec::new() };
    let mat_of = |role_i: usize, idx: usize| -> &Vec<f32> {
        if alpha_on { &role_mats[role_i][idx] } else { &mats[idx] }
    };
    let mut dw_roles: Vec<Vec<Vec<f32>>> = (0..nrole)
        .map(|_| specs.iter().map(|s| vec![0.0; s.rows * s.cols]).collect()).collect();
    let mut loss = 0.0f64;
    let mut tokens = 0usize;
    let head_idx = specs.len() - 1;
    let eff = model.effective_layers();

    for (ex_idx, ex) in examples.iter().enumerate() {
        let role_i = if alpha_on { ex.role % cfg.roles.max(1) } else { 0 };
        let t_len = ex.tokens.len().saturating_sub(1);
        if t_len == 0 {
            continue;
        }
        let raw = conditioning_raw(model, ex.role);
        let cond: Vec<(f32, f32)> = (0..eff)
            .map(|e| {
                let l = e % cfg.layers;
                let iter = e / cfg.layers;
                let outs = 2 * cfg.layers;
                (
                    raw[2 * l] + model.params[model.iter_off + iter * outs + 2 * l],
                    1.0 + 0.5 * (raw[2 * l + 1] + model.params[model.iter_off + iter * outs + 2 * l + 1]).tanh(),
                )
            })
            .collect();
        // ---- forward
        let mut caches: Vec<StepCache> = Vec::with_capacity(t_len);
        let mut mat_state: Vec<Vec<f32>> = (0..eff)
            .map(|e| {
                let comp = component_of(e);
                if comp == COMP_ROSA_SULORA { Vec::new() } else { model.initial_state(comp) }
            })
            .collect();
        let mut rosa_hist: Vec<Vec<u16>> = vec![Vec::new(); eff];
        let mut logits_all: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        let mut x_final: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let mut emb = vec![0.0; h];
            model.embed(ex.tokens[t] as usize, &mut emb);
            let mut x = emb.clone();
            let mut cache = StepCache { comps: Vec::new() };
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
                    |idx, inp_, out_| {
                        matvec_dense(mat_of(role_i, idx), specs[idx].rows, specs[idx].cols, inp_, out_);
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
            let mut logits = vec![0.0; cfg.vocab];
            matvec_dense(mat_of(role_i, head_idx), cfg.vocab, h, &x, &mut logits);
            for i in 0..cfg.vocab {
                logits[i] += model.params[model.head.b_off + i];
            }
            logits_all.push(logits);
            x_final.push(x);
            caches.push(cache);
        }
        // ---- head gradients + loss
        // Per-example loss normalization: each example contributes equally
        // regardless of answer length. Token-normalized gradients let long
        // code-patch answers dominate short arithmetic/copy/tool answers,
        // which starved those families (exact-match 0) in earlier runs.
        let masked = (0..t_len).filter(|&t| ex.mask.get(t + 1).copied().unwrap_or(false)).count().max(1);
        let ex_scale = 1.0 / masked as f32;
        let mut dx_top: Vec<Vec<f32>> = vec![vec![0.0; h]; t_len];
        for t in 0..t_len {
            if !ex.mask.get(t + 1).copied().unwrap_or(false) {
                continue;
            }
            let logits = &logits_all[t];
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0.0f64;
            let mut probs = vec![0.0f32; cfg.vocab];
            for i in 0..cfg.vocab {
                probs[i] = (logits[i] - max).exp();
                sum += probs[i] as f64;
            }
            let target = ex.tokens[t + 1] as usize;
            loss += -((probs[target] as f64 / sum).max(1e-12)).ln();
            tokens += 1;
            let mut dlogits = vec![0.0f32; cfg.vocab];
            for i in 0..cfg.vocab {
                dlogits[i] = probs[i] / sum as f32;
            }
            dlogits[target] -= 1.0;
            for v in dlogits.iter_mut() { *v *= ex_scale; }
            // Teacher distillation: KL(student || teacher top-k) gradient
            // is p - q on the teacher support (q renormalized), weighted.
            if let Some(soft) = soft {
                if let Some((_, topk)) = soft.get(ex_idx).and_then(|v| v.iter().find(|(pos, _)| *pos == t)) {
                    let qsum: f32 = topk.iter().map(|(_, q)| *q).sum();
                    if qsum > 0.0 {
                        for i in 0..cfg.vocab {
                            dlogits[i] += kl_weight * ex_scale * probs[i] / sum as f32;
                        }
                        for (tok, q) in topk {
                            let qn = q / qsum;
                            dlogits[*tok as usize] -= kl_weight * ex_scale * qn;
                            loss += kl_weight as f64 * (-(qn as f64) * ((probs[*tok as usize] as f64 / sum).max(1e-12)).ln());
                        }
                    }
                }
            }
            for r in 0..cfg.vocab {
                grad[model.head.b_off + r] += dlogits[r];
                let row = &mut dw_roles[role_i][head_idx][r * h..(r + 1) * h];
                for c in 0..h {
                    row[c] += dlogits[r] * x_final[t][c];
                }
            }
            matvec_t_dense(mat_of(role_i, head_idx), cfg.vocab, h, &dlogits, &mut dx_top[t]);
        }
        // ---- backward (stop-gradient state carry)
        let mut dx_in: Vec<Vec<Vec<f32>>> =
            (0..eff).map(|_| vec![vec![0.0; h]; t_len]).collect();
        let mut dcond_raw = vec![0.0f32; 2 * cfg.layers];
        for t in (0..t_len).rev() {
            for e in (0..eff).rev() {
                let l = e % cfg.layers;
                let iter = e / cfg.layers;
                let comp = component_of(e);
                let cache = &caches[t].comps[e];
                let mut dx_next = if e + 1 < eff {
                    dx_in[e + 1][t].clone()
                } else {
                    dx_top[t].clone()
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
                    // ROSA embedding codes
                    for ch in 0..ROSA_CHANNELS {
                        let pat = cache.patterns[ch];
                        let code_base = model.rosa_off + (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM;
                        for m in 0..ROSA_CODE_DIM {
                            let mut acc = 0.0;
                            for c in 0..h {
                                acc += dout[c] * 0.1
                                    * basis_trit(cfg.seed ^ 0x205a, (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM + m, 0, c);
                            }
                            grad[code_base + m] += acc;
                        }
                    }
                    // SuLoRA backward
                    let mut dy = vec![0.0; SULORA_DIM];
                    for m in 0..SULORA_DIM {
                        let mut acc = 0.0;
                        for c in 0..h {
                            acc += dout[c] * basis_trit(cfg.seed ^ 0x501a, m, 0, c);
                        }
                        dy[m] = acc / (SULORA_DIM as f32).sqrt();
                    }
                    let mut ds = vec![0.0; SULORA_DIM];
                    let mut dz = vec![0.0; SULORA_DIM];
                    for m in 0..SULORA_DIM {
                        let s_m: f32 = (0..SULORA_EXPERTS)
                            .map(|ex| cache.router_w[ex] * model.params[model.sulora_off + ex * SULORA_DIM + m])
                            .sum();
                        ds[m] = dy[m] * cache.sulora_z[m];
                        dz[m] = dy[m] * s_m;
                    }
                    let mut dw_router = vec![0.0; SULORA_EXPERTS];
                    for ex in 0..SULORA_EXPERTS {
                        for m in 0..SULORA_DIM {
                            grad[model.sulora_off + ex * SULORA_DIM + m] += cache.router_w[ex] * ds[m];
                            dw_router[ex] += ds[m] * model.params[model.sulora_off + ex * SULORA_DIM + m];
                        }
                    }
                    let dot: f32 = dw_router.iter().zip(cache.router_w.iter()).map(|(a, b)| a * b).sum();
                    let dlogits: Vec<f32> = (0..SULORA_EXPERTS)
                        .map(|ex| cache.router_w[ex] * (dw_router[ex] - dot))
                        .collect();
                    for r in 0..SULORA_EXPERTS {
                        grad[specs[12].b_off + r] += dlogits[r];
                        let row = &mut dw_roles[role_i][12][r * h..(r + 1) * h];
                        for c in 0..h {
                            row[c] += dlogits[r] * cache.inp[c];
                        }
                    }
                    let mut tmp = vec![0.0; h];
                    matvec_t_dense(mat_of(role_i, 12), SULORA_EXPERTS, h, &dlogits, &mut tmp);
                    for c in 0..h {
                        let mut acc = 0.0;
                        for m in 0..SULORA_DIM {
                            acc += basis_trit(cfg.seed ^ 0x501a, m, 0, c) * dz[m];
                        }
                        dinp[c] = tmp[c] + acc / (h as f32).sqrt();
                    }
                } else {
                    // Matrix-state component backward (local step only).
                    let base = comp * 4;
                    let decay = sigmoid(cache.gate[0]);
                    let write = sigmoid(cache.gate[1]);
                    let eta = 0.25 * sigmoid(model.params[model.eta_off]);
                    let a = 1.0 / (dh as f32).sqrt();
                    let mut dq = vec![0.0; h];
                    let mut dk = vec![0.0; h];
                    let mut dv = vec![0.0; h];
                    let mut ddecay = 0.0f32;
                    let mut dwrite = 0.0f32;
                    let mut deta = 0.0f32;
                    for head in 0..cfg.heads {
                        let off = head * dh;
                        let s_off = head * dh * dh;
                        let q_raw: Vec<f32> = cache.q[off..off + dh].to_vec();
                        let k_raw: Vec<f32> = cache.k[off..off + dh].to_vec();
                        let v: Vec<f32> = cache.v[off..off + dh].to_vec();
                        let (mut q, mut k) = (q_raw.clone(), k_raw.clone());
                        let (mut qn_norm, mut kn_norm) = (1.0f32, 1.0f32);
                        if comp == COMP_GATED_DELTA {
                            qn_norm = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                            kn_norm = k.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                            for x in q.iter_mut() { *x /= qn_norm; }
                            for x in k.iter_mut() { *x /= kn_norm; }
                        }
                        // Recompute S_new and pred from s_prev.
                        let mut pred = vec![0.0; dh];
                        for i in 0..dh {
                            for j in 0..dh {
                                pred[i] += cache.s_prev[s_off + i * dh + j] * k[j];
                            }
                        }
                        let denom = k.iter().map(|x| x * x).sum::<f32>() + 1.0;
                        let mut s_new = vec![0.0; dh * dh];
                        for i in 0..dh {
                            for j in 0..dh {
                                let update = match comp {
                                    COMP_STATE_MATRIX => write * a * v[i] * k[j],
                                    COMP_TTT => eta * (v[i] - pred[i]) * k[j] / denom,
                                    _ => write * (v[i] - pred[i]) * k[j],
                                };
                                s_new[i * dh + j] = decay * cache.s_prev[s_off + i * dh + j] + update;
                            }
                        }
                        // dS from readout out = a * S_new q
                        let mut ds = vec![0.0; dh * dh];
                        for i in 0..dh {
                            for j in 0..dh {
                                ds[i * dh + j] = a * dout[off + i] * q[j];
                            }
                        }
                        let mut dq_h = vec![0.0; dh];
                        for j in 0..dh {
                            let mut acc = 0.0;
                            for i in 0..dh {
                                acc += s_new[i * dh + j] * dout[off + i];
                            }
                            dq_h[j] = a * acc;
                        }
                        for i in 0..dh {
                            for j in 0..dh {
                                ddecay += ds[i * dh + j] * cache.s_prev[s_off + i * dh + j];
                            }
                        }
                        let err: Vec<f32> = (0..dh).map(|i| v[i] - pred[i]).collect();
                        // ds_k = dS^T err etc.
                        let mut ds_err = vec![0.0; dh]; // dS^T err
                        let mut ds_k = vec![0.0; dh]; // dS k
                        let mut ds_v = vec![0.0; dh];
                        for j in 0..dh {
                            for i in 0..dh {
                                ds_err[j] += ds[i * dh + j] * err[i];
                                ds_v[j] += ds[i * dh + j] * v[i];
                            }
                        }
                        for i in 0..dh {
                            for j in 0..dh {
                                ds_k[i] += ds[i * dh + j] * k[j];
                            }
                        }
                        let ds_outer_err_k: f32 = (0..dh).map(|i| ds_k[i] * err[i]).sum();
                        let ds_outer_v_k: f32 = (0..dh).map(|i| ds_k[i] * v[i]).sum();
                        let mut dk_h = vec![0.0; dh];
                        let mut dv_h = vec![0.0; dh];
                        match comp {
                            COMP_STATE_MATRIX => {
                                dwrite += a * ds_outer_v_k;
                                for i in 0..dh {
                                    dv_h[i] = write * a * ds_k[i];
                                    dk_h[i] = write * a * ds_v[i];
                                }
                            }
                            COMP_TTT => {
                                deta += ds_outer_err_k / denom;
                                for i in 0..dh {
                                    dv_h[i] = eta / denom * ds_k[i];
                                }
                                // derr = eta/denom * dS k ; dk via pred and update
                                let derr: Vec<f32> = ds_k.iter().map(|x| eta / denom * x).collect();
                                for j in 0..dh {
                                    let mut acc = 0.0;
                                    for i in 0..dh {
                                        acc += cache.s_prev[s_off + i * dh + j] * derr[i];
                                    }
                                    dk_h[j] = eta / denom * ds_err[j]
                                        - eta * ds_outer_err_k / (denom * denom) * 2.0 * k[j]
                                        - acc;
                                }
                            }
                            _ => {
                                dwrite += ds_outer_err_k;
                                for i in 0..dh {
                                    dv_h[i] = write * ds_k[i];
                                }
                                let derr: Vec<f32> = ds_k.iter().map(|x| write * x).collect();
                                for j in 0..dh {
                                    let mut acc = 0.0;
                                    for i in 0..dh {
                                        acc += cache.s_prev[s_off + i * dh + j] * derr[i];
                                    }
                                    dk_h[j] = write * ds_err[j] - acc;
                                }
                            }
                        }
                        if comp == COMP_GATED_DELTA {
                            let qdot: f32 = dq_h.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                            let kdot: f32 = dk_h.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
                            for i in 0..dh {
                                dq[off + i] = (dq_h[i] - q[i] * qdot) / qn_norm;
                                dk[off + i] = (dk_h[i] - k[i] * kdot) / kn_norm;
                            }
                        } else {
                            for i in 0..dh {
                                dq[off + i] = dq_h[i];
                                dk[off + i] = dk_h[i];
                            }
                        }
                        for i in 0..dh {
                            dv[off + i] = dv_h[i];
                        }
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
            let byte = ex.tokens[t] as usize;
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
                        acc += d[r * spec.cols + c] * b[k * spec.rows * spec.cols + r * spec.cols + c] as f32;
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
            let latent: Vec<f32> = model.params[model.role_off + role * cfg.role_dim..][..cfg.role_dim].to_vec();
            let mut hid = vec![0.0f32; r_];
            for j in 0..r_ {
                let mut acc = model.params[base + cfg.role_dim * r_ + j];
                for d in 0..cfg.role_dim { acc += latent[d] * model.params[base + d * r_ + j]; }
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
    BatchGrad { loss, tokens, examples: examples.len(), grad }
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
    train_impl(model, pool, steps, batch, lr, seed, log_every, None, 0, false, None)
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
    train_impl(model, pool, steps, batch, lr, seed, log_every, Some(eval_pool), eval_every, restore_best, None)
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
    train_impl(model, pool, steps, batch, lr, seed, log_every, Some(eval_pool), eval_every, false, Some(ckpt_path))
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
    let mut adam_m = vec![0.0f32; n];
    let mut adam_v = vec![0.0f32; n];
    let mut last_loss = f64::NAN;
    let mut total_tokens = 0usize;
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(4);
    let max_loops = model.cfg.loops.max(1);
    let basis = model.basis_cache();
    let mut curve: Vec<(usize, f64, f64)> = Vec::new();
    let mut best_step = steps;
    let mut best_heldout = f64::INFINITY;
    let mut best_params: Vec<f32> = Vec::new();
    let mut final_heldout = f64::NAN;
    for step in 1..=steps {
        if model.cfg.random_loops && max_loops > 1 {
            model.cfg.loops = 1 + rng.below(max_loops);
        }
        let examples: Vec<Example> =
            (0..batch).map(|_| pool[rng.below(pool.len())].clone()).collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = model.materialize_role_mats(&basis);
        let chunk = (batch + threads - 1) / threads;
        let results: Vec<BatchGrad> = std::thread::scope(|scope| {
            let handles: Vec<_> = examples
                .chunks(chunk)
                .map(|part| scope.spawn(|| batch_grad(model, &mats, &basis, part, None, 0.0)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut grad = vec![0.0f32; n];
        let mut loss = 0.0;
        let mut tokens = 0usize;
        let mut n_examples = 0usize;
        for r in results {
            loss += r.loss;
            tokens += r.tokens;
            n_examples += r.examples;
            for i in 0..n {
                grad[i] += r.grad[i];
            }
        }
        if tokens == 0 {
            continue;
        }
        total_tokens += tokens;
        last_loss = loss / tokens as f64;
        // Gradients are per-example normalized in batch_grad; average over
        // examples so short-answer families are not token-starved.
        let scale = 1.0 / n_examples.max(1) as f32;
        let mut norm = 0.0f64;
        for g in grad.iter_mut() {
            *g *= scale;
            norm += (*g as f64) * (*g as f64);
        }
        let norm = norm.sqrt() as f32;
        if norm > 5.0 {
            for g in grad.iter_mut() {
                *g *= 5.0 / norm;
            }
        }
        let cur_lr = lr_at(step, steps, lr);
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        for i in 0..n {
            adam_m[i] = b1 * adam_m[i] + (1.0 - b1) * grad[i];
            adam_v[i] = b2 * adam_v[i] + (1.0 - b2) * grad[i] * grad[i];
            let mhat = adam_m[i] / bc1;
            let vhat = adam_v[i] / bc2;
            model.params[i] -= cur_lr * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * model.params[i]);
        }
        if log_every > 0 && (step % log_every == 0 || step == 1) {
            eprintln!(
                "step {step}/{steps} loss {last_loss:.4} tokens {tokens} elapsed {:.1}s",
                start.elapsed().as_secs_f64()
            );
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
                    if let Some(path) = ckpt_path {
                        match save_checkpoint(model, path) {
                            Ok(bytes) => eprintln!("  checkpoint saved {path} ({bytes} B) best@{step}"),
                            Err(e) => eprintln!("  checkpoint save failed: {e}"),
                        }
                    }
                }
                if step == steps { final_heldout = hl; }
                eprintln!("  eval step {step} heldout {hl:.4} best {best_heldout:.4}@{best_step}");
            }
        }
    }
    model.cfg.loops = max_loops;
    if restore_best && !best_params.is_empty() {
        model.params = best_params.clone();
    }
    TrainReport {
        steps,
        final_loss: last_loss,
        tokens: total_tokens,
        seconds: start.elapsed().as_secs_f64(),
        curve,
        best_step,
        best_heldout_loss: if best_heldout.is_finite() { best_heldout } else { f64::NAN },
        final_heldout_loss: final_heldout,
        best_params: if restore_best { Vec::new() } else { best_params },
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
    let mut adam_m = vec![0.0f32; n];
    let mut adam_v = vec![0.0f32; n];
    let mut last_loss = f64::NAN;
    let mut total_tokens = 0usize;
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(4);
    let max_loops = model.cfg.loops.max(1);
    let basis = model.basis_cache();
    for step in 1..=steps {
        if model.cfg.random_loops && max_loops > 1 {
            model.cfg.loops = 1 + rng.below(max_loops);
        }
        let picked: Vec<(Example, SoftTargets)> =
            (0..batch).map(|_| pool[rng.below(pool.len())].clone()).collect();
        let examples: Vec<Example> = picked.iter().map(|(e, _)| e.clone()).collect();
        let soft: Vec<SoftTargets> = picked.into_iter().map(|(_, s)| s).collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = model.materialize_role_mats(&basis);
        let chunk = (batch + threads - 1) / threads;
        let results: Vec<BatchGrad> = std::thread::scope(|scope| {
            let handles: Vec<_> = examples
                .chunks(chunk)
                .zip(soft.chunks(chunk))
                .map(|(part, spart)| scope.spawn(|| batch_grad(model, &mats, &basis, part, Some(spart), kl_weight)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut grad = vec![0.0f32; n];
        let mut loss = 0.0;
        let mut tokens = 0usize;
        let mut n_examples = 0usize;
        for r in results {
            loss += r.loss;
            tokens += r.tokens;
            n_examples += r.examples;
            for i in 0..n {
                grad[i] += r.grad[i];
            }
        }
        if tokens == 0 {
            continue;
        }
        total_tokens += tokens;
        last_loss = loss / tokens as f64;
        // Gradients are per-example normalized in batch_grad; average over
        // examples so short-answer families are not token-starved.
        let scale = 1.0 / n_examples.max(1) as f32;
        let mut norm = 0.0f64;
        for g in grad.iter_mut() {
            *g *= scale;
            norm += (*g as f64) * (*g as f64);
        }
        let norm = norm.sqrt() as f32;
        if norm > 5.0 {
            for g in grad.iter_mut() {
                *g *= 5.0 / norm;
            }
        }
        let cur_lr = lr_at(step, steps, lr);
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        for i in 0..n {
            adam_m[i] = b1 * adam_m[i] + (1.0 - b1) * grad[i];
            adam_v[i] = b2 * adam_v[i] + (1.0 - b2) * grad[i] * grad[i];
            let mhat = adam_m[i] / bc1;
            let vhat = adam_v[i] / bc2;
            model.params[i] -= cur_lr * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * model.params[i]);
        }
        if log_every > 0 && (step % log_every == 0 || step == 1) {
            eprintln!(
                "step {step}/{steps} loss {last_loss:.4} tokens {tokens} elapsed {:.1}s",
                start.elapsed().as_secs_f64()
            );
        }
    }
    model.cfg.loops = max_loops;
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
    let max_w = teachers.iter().map(|t| t.weight).fold(0.0f32, f32::max).max(1e-6);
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
    (if tokens > 0 { loss / tokens as f64 } else { f64::NAN }, tokens)
}

/// Greedy BPE generation after prompt; stops at newline or max_tokens.
/// Constrained decoding: only tokens decoding to printable ASCII / newline.
pub fn generate(model: &KeimModel, role: usize, prompt: &str, max_tokens: usize) -> String {
    let tok = model.tokenizer.as_ref().expect("keimkern model needs BPE tokenizer");
    let mut st = model.new_state(role);
    let mut logits = Vec::new();
    for t in tok.encode(prompt) {
        logits = model.step(&mut st, t);
    }
    let mut out = String::new();
    for _ in 0..max_tokens {
        let next = logits
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                *i > 0
                    && tok.vocabulary()[*i]
                        .chars()
                        .all(|c| c == '\n' || (' '..='~').contains(&c))
            })
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        if next == 0 {
            break;
        }
        let piece = tok.decode(&[next]);
        if let Some(pos) = piece.find('\n') {
            out.push_str(&piece[..pos]);
            break;
        }
        out.push_str(&piece);
        logits = model.step(&mut st, next);
    }
    out
}

/// Sampling controls for conversation/coding inference.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32, // 0 = greedy
    pub top_k: usize,     // 0 = off
    pub top_p: f32,       // 1.0 = off
    pub repetition_penalty: f32, // 1.0 = off
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub seed: u64,
}
impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.7, top_k: 40, top_p: 0.95, repetition_penalty: 1.1,
               max_tokens: 128, stop: vec!["\n".into()], seed: 42 }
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
/// through the state before generation (they also persist).
pub fn generate_streaming<F: FnMut(&str) -> bool>(
    model: &KeimModel,
    state: &mut KeimState,
    role: Option<usize>,
    prompt: &str,
    params: &SamplingParams,
    mut on_piece: F,
) -> StreamReport {
    let start = std::time::Instant::now();
    let tok = model.tokenizer.as_ref().expect("keimkern model needs BPE tokenizer");
    if let Some(r) = role {
        state.cond = model.conditioning(r);
        state.alpha_gates = model.alpha_gates(r);
    }
    let mut logits = Vec::new();
    for t in tok.encode(prompt) {
        logits = model.step(state, t);
    }
    let mut rng = Rng::new(params.seed);
    let mut history: Vec<usize> = Vec::new();
    let mut text = String::new();
    let mut stopped_by = "max_tokens".to_string();
    for _ in 0..params.max_tokens {
        // Candidate set: printable-ASCII tokens (constrained decoding).
        let mut cand: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                *i > 0
                    && tok.vocabulary()[*i]
                        .chars()
                        .all(|c| c == '\n' || (' '..='~').contains(&c))
            })
            .map(|(i, &l)| {
                let mut l = l;
                if params.repetition_penalty != 1.0 && history.contains(&i) {
                    l = if l > 0.0 { l / params.repetition_penalty }
                        else { l * params.repetition_penalty };
                }
                (i, l)
            })
            .collect();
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
            for p in probs.iter_mut() { *p /= sum; }
            if params.top_p < 1.0 {
                let mut cum = 0.0;
                let mut keep = probs.len();
                for (i, p) in probs.iter().enumerate() {
                    cum += p;
                    if cum >= params.top_p as f64 { keep = i + 1; break; }
                }
                cand.truncate(keep);
                probs.truncate(keep);
                let s: f64 = probs.iter().sum();
                for p in probs.iter_mut() { *p /= s; }
            }
            let mut r = (rng.next_u64() % 1_000_000) as f64 / 1_000_000.0;
            let mut pick = cand[0].0;
            for (i, p) in probs.iter().enumerate() {
                if r < *p { pick = cand[i].0; break; }
                r -= p;
            }
            pick
        };
        let piece = tok.decode(&[next]);
        history.push(next);
        text.push_str(&piece);
        if let Some(stop) = params.stop.iter().find(|s| !s.is_empty() && text.ends_with(s.as_str())) {
            text.truncate(text.len() - stop.len());
            stopped_by = format!("stop:{stop:?}");
            break;
        }
        if !on_piece(&piece) {
            stopped_by = "callback".into();
            break;
        }
        logits = model.step(state, next);
    }
    let seconds = start.elapsed().as_secs_f64();
    StreamReport {
        tokens: history.len(),
        tok_per_sec: if seconds > 0.0 { history.len() as f64 / seconds } else { 0.0 },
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
        let answer_tokens = tok.encode(&format!("{}
", self.answer));
        let mut tokens: Vec<u32> = prompt_tokens.iter().map(|&t| t as u32).collect();
        let mut mask = vec![false; tokens.len()];
        for t in answer_tokens {
            tokens.push(t as u32);
            mask.push(true);
        }
        Example { tokens, mask, role: self.role }
    }
}

const TRAIN_NAMES: &[&str] = &["Ada", "Ben", "Cora", "Dev", "Elif", "Finn", "Gia", "Hugo", "Ines", "Jonas", "Kira", "Liam", "Mina", "Noah", "Ola", "Piotr"];
const HELD_NAMES: &[&str] = &["Quinn", "Rhea", "Sven", "Tara", "Umar", "Vera", "Wren", "Yusuf", "Zelda", "Amos", "Bree", "Cato"];
const TRAIN_CITIES: &[&str] = &["Paris", "Oslo", "Lima", "Cairo", "Perth", "Kyoto", "Berlin", "Austin", "Nairobi", "Lisbon", "Toronto", "Hanoi"];
const HELD_CITIES: &[&str] = &["Reykjavik", "Quito", "Gdansk", "Hobart", "Izmir", "Juneau", "Kigali", "Lublin", "Mostar", "Nantes"];
const TRAIN_COLORS: &[&str] = &["red", "blue", "green", "amber", "violet", "teal", "coral", "ivory"];
const HELD_COLORS: &[&str] = &["magenta", "ochre", "slate", "turquoise", "burgundy", "chartreuse"];
const TRAIN_FILES: &[&str] = &["main.rs", "lib.rs", "notes.md", "data.json", "app.py", "index.html", "config.toml", "test.rs"];
const HELD_FILES: &[&str] = &["parser.rs", "schema.sql", "README.md", "worker.py", "styles.css", "deploy.yaml", "model.rs"];


fn synth_word(rng: &mut Rng, capital: bool) -> String {
    const ON: &[&str] = &["ba","cor","da","el","far","gal","ha","il","jor","ka","lim","mor","na","or","pel","quil","ra","sol","ta","ur","vel","wa","ya","zor","bren","cal","dor","est","fal","gor","hel","is","kel","lor","mel","nor","ost","per","rin","sel","tor","val"];
    const END: &[&str] = &["a","an","en","ia","in","on","or","us","ek","ik","ov","ar","er","il","um","et"];
    let mut w = format!("{}{}", rng.pick(ON), rng.pick(END));
    if rng.below(3) == 0 { w = format!("{}{}", w, rng.pick(END)); }
    if capital { w[..1].to_uppercase() + &w[1..] } else { w }
}

fn gen_task(rng: &mut Rng, heldout: bool) -> Task {
    let colors = if heldout { HELD_COLORS } else { TRAIN_COLORS };
    // Train entities are freshly synthesized per example (copying is the only
    // strategy that works); held-out entities come from disjoint fixed pools.
    let name_owned;
    let city_owned;
    let file_owned;
    let name: &str = if heldout { rng.pick(HELD_NAMES) } else { name_owned = synth_word(rng, true); &name_owned };
    let city: &str = if heldout { rng.pick(HELD_CITIES) } else { city_owned = synth_word(rng, true); &city_owned };
    let file: &str = if heldout { rng.pick(HELD_FILES) } else {
        file_owned = format!("{}.{}", synth_word(rng, false), rng.pick(&["rs","md","json","py","html","toml","css","yaml","sql"]));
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

/// Text examples: fixed-length BPE token chunks, loss on all positions.
pub fn text_examples(text: &str, tok: &BpeTokenizer, chunk: usize, max_chunks: usize) -> Vec<Example> {
    tok.encode(text)
        .chunks(chunk)
        .take(max_chunks)
        .filter(|c| c.len() > 16)
        .map(|c| Example {
            tokens: c.iter().map(|&t| t as u32).collect(),
            mask: vec![true; c.len()],
            role: ROLE_TEXT,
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
pub fn tokenizer_bytes(model: &KeimModel) -> usize {
    match &model.tokenizer {
        None => 0,
        Some(tok) => {
            24 + tok.vocabulary().iter().map(|t| 4 + t.len()).sum::<usize>()
                + tok.merges().len() * 8
        }
    }
}
pub fn save_checkpoint(model: &KeimModel, path: &str) -> std::io::Result<usize> {
    let cfg = &model.cfg;
    let mut buf = Vec::new();
    buf.extend_from_slice(if cfg.alpha_hyper_rank > 0 { MAGIC3 } else { MAGIC });
    for v in [
        cfg.vocab as u64, cfg.hidden as u64, cfg.layers as u64, cfg.basis_k as u64,
        cfg.rank as u64, cfg.emb_dim as u64, cfg.conv_width as u64, cfg.roles as u64,
        cfg.role_dim as u64, cfg.seed, cfg.dense as u64, cfg.loops as u64, cfg.adaptive_halting as u64, cfg.heads as u64,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    if cfg.alpha_hyper_rank > 0 {
        buf.extend_from_slice(&(cfg.alpha_hyper_rank as u64).to_le_bytes());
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
    std::fs::write(path, &buf)?;
    Ok(buf.len())
}
pub fn load_checkpoint(path: &str) -> std::io::Result<KeimModel> {
    let buf = std::fs::read(path)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let is_v3 = buf.len() >= 8 && &buf[..8] == MAGIC3;
    if buf.len() < 8 + 112 || (&buf[..8] != MAGIC && !is_v3) {
        return Err(bad("bad keimkern checkpoint"));
    }
    let get = |i: usize| u64::from_le_bytes(buf[8 + i * 8..16 + i * 8].try_into().unwrap());
    let cfg = KeimConfig {
        vocab: get(0) as usize,
        hidden: get(1) as usize,
        layers: get(2) as usize,
        basis_k: get(3) as usize,
        rank: get(4) as usize,
        emb_dim: get(5) as usize,
        conv_width: get(6) as usize,
        roles: get(7) as usize,
        role_dim: get(8) as usize,
        seed: get(9),
        dense: get(10) != 0,
        loops: get(11) as usize,
        random_loops: true,
        adaptive_halting: get(12) != 0,
        halt_threshold: 0.05,
        heads: get(13) as usize,
        alpha_hyper_rank: if is_v3 { get(14) as usize } else { 0 },
    };
    let mut model = KeimModel::new(cfg);
    let mut pos = 8 + 112 + if is_v3 { 8 } else { 0 };
    let read_u64 = |buf: &[u8], pos: &mut usize| -> std::io::Result<u64> {
        if *pos + 8 > buf.len() { return Err(bad("truncated checkpoint")); }
        let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        Ok(v)
    };
    let vocab_len = read_u64(&buf, &mut pos)? as usize;
    if vocab_len > 0 {
        let base = read_u64(&buf, &mut pos)? as usize;
        let mut vocabulary = Vec::with_capacity(vocab_len);
        for _ in 0..vocab_len {
            if pos + 4 > buf.len() { return Err(bad("truncated tokenizer")); }
            let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > buf.len() { return Err(bad("truncated tokenizer")); }
            vocabulary.push(String::from_utf8_lossy(&buf[pos..pos + len]).into_owned());
            pos += len;
        }
        let merges_len = read_u64(&buf, &mut pos)? as usize;
        let mut merges = Vec::with_capacity(merges_len);
        for _ in 0..merges_len {
            if pos + 8 > buf.len() { return Err(bad("truncated merges")); }
            let a = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            let b = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            merges.push((a, b));
        }
        model.tokenizer = Some(
            BpeTokenizer::from_parts(vocabulary, base, merges).map_err(|e| bad(&e))?,
        );
    }
    if pos + model.params.len() * 4 > buf.len() {
        return Err(bad("truncated checkpoint params"));
    }
    for i in 0..model.params.len() {
        model.params[i] = f32::from_le_bytes(buf[pos + i * 4..pos + i * 4 + 4].try_into().unwrap());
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
    let mut best = KeimConfig { vocab, hidden: 16, layers, dense: true, ..Default::default() };
    let mut best_diff = usize::MAX;
    for hidden in (16..=160).step_by(4) {
        let cfg = KeimConfig { vocab, hidden, layers, dense: true, ..Default::default() };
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
        KeimConfig { vocab: 192, hidden: 32, heads: 2, layers: 2, basis_k: 3, rank: 2, emb_dim: 4, ..Default::default() }
    }
    fn small_model() -> KeimModel {
        let tasks = gen_tasks(200, false, 3);
        let text: String = tasks.iter().map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
        let tok = train_tokenizer(&text, 192).unwrap();
        let mut cfg = small();
        cfg.vocab = tok.vocabulary().len();
        let mut model = KeimModel::new(cfg);
        model.tokenizer = Some(tok);
        model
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
        let bg = batch_grad(&model, &mats, &model.basis_cache(), &examples, None, 0.0);
        let loss_of = |m: &KeimModel| -> f64 {
            let ex: Vec<Example> = examples.clone();
            let (l, n) = eval_loss(m, &ex);
            l * n as f64
        };
        // eval_loss uses inference path; batch_grad loss must agree (parity).
        assert!((bg.loss - loss_of(&model)).abs() < 0.05, "train/infer loss {} vs {}", bg.loss, loss_of(&model));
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
        assert_eq!(bytes, 120 + tokenizer_bytes(&model) + model.learned_bytes());
        let loaded = load_checkpoint(path.to_str().unwrap()).unwrap();
        assert_eq!(loaded.params, model.params);
        assert_eq!(loaded.tokenizer, model.tokenizer);
        let out = generate(&loaded, ROLE_CHAT, "Q: 2+2=\nA: ", 8);
        assert!(out.chars().count() <= 64);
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
        // Copy shared params (layout appends generator at the end).
        hyper.params[..base.params.len()].copy_from_slice(&base.params);
        for role in 0..4 {
            for (g, b) in hyper.alpha_gates(role) {
                assert_eq!((g, b), (1.0, 0.0));
            }
        }
        assert!(hyper.alpha_hyper_bytes() > 0);
        assert_eq!(hyper.learned_bytes() - base.learned_bytes(), hyper.alpha_hyper_bytes());
        let tasks = gen_tasks(20, false, 5);
        let pool: Vec<Example> = tasks.iter().map(|t| t.example(&tok)).collect();
        let (l0, _) = eval_loss(&base, &pool);
        let (l1, _) = eval_loss(&hyper, &pool);
        assert!((l0 - l1).abs() < 1e-6, "identity init loss {l0} vs {l1}");
        // v3 checkpoint round-trip preserves rank + params; legacy (rank 0)
        // still writes/loads as before.
        let path = std::env::temp_dir().join("keimkern_alpha_hyper.ckpt");
        save_checkpoint(&hyper, path.to_str().unwrap()).unwrap();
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
        let mut cfg = model.cfg.clone();
        cfg.alpha_hyper_rank = 4;
        let shared = model.params.clone();
        model = KeimModel::new(cfg);
        model.params[..shared.len()].copy_from_slice(&shared);
        model.tokenizer = Some(tok.clone());
        // Perturb generator off zero so all paths carry gradient.
        let mut rng = Rng::new(7);
        for i in model.alpha_hyper_off..model.params.len() {
            model.params[i] += rng.gauss() * 0.2;
        }
        let tasks = gen_tasks(6, false, 11);
        let examples: Vec<Example> = tasks.iter().map(|t| {
            let mut ex = t.example(&tok);
            ex.tokens.truncate(2);
            ex.mask.truncate(2);
            ex.mask[1] = true;
            ex
        }).collect();
        let specs = model.all_specs();
        let mats: Vec<Vec<f32>> = specs.iter().map(|sp| model.materialize_train(sp)).collect();
        let bg = batch_grad(&model, &mats, &model.basis_cache(), &examples, None, 0.0);
        let loss_of = |m: &KeimModel| -> f64 {
            let (l, n) = eval_loss(m, &examples);
            l * n as f64
        };
        assert!((bg.loss - loss_of(&model)).abs() < 0.05,
            "alpha-hyper train/infer parity {} vs {}", bg.loss, loss_of(&model));
        // Check generator + role-latent gradients numerically.
        let eps = 1e-3f32;
        let mut checked = 0;
        let idxs: Vec<usize> = (model.alpha_hyper_off..model.params.len()).step_by(37)
            .chain((model.role_off..model.role_off + model.cfg.roles * model.cfg.role_dim).step_by(3))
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
                assert!(rel < 0.08 || (numeric - analytic).abs() < 2e-3,
                    "alpha param {i}: numeric {numeric} analytic {analytic}");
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
            let recs: Vec<(Example, SoftTargets)> = tasks.iter()
                .filter(|t| fams.contains(&t.family))
                .map(|t| (t.example(&tok), Vec::new())).collect();
            let held: Vec<Example> = recs.iter().take(10).map(|(e, _)| e.clone()).collect();
            TeacherSpec { name: name.into(), source_type: "teacher-jsonl".into(), weight: 1.0, records: recs, heldout: held }
        };
        let teachers = vec![mk("a", &["arithmetic", "recall"]), mk("b", &["code_patch", "tool_call"])];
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
        let pool: Vec<(Example, SoftTargets)> = tasks.iter().map(|t| {
            let ex = t.example(&tok);
            // Teacher top-k: gold token with prob 0.9 (synthetic teacher).
            let soft: SoftTargets = (0..ex.tokens.len().saturating_sub(1))
                .filter(|t| ex.mask.get(t + 1).copied().unwrap_or(false))
                .map(|t| (t, vec![(ex.tokens[t + 1] as usize, 0.9f32)]))
                .collect();
            (ex, soft)
        }).collect();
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
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(4);
    let chunk = (examples.len() + threads - 1) / threads.max(1);
    let results: Vec<BatchGrad> = std::thread::scope(|scope| {
        let handles: Vec<_> = examples
            .chunks(chunk.max(1))
            .map(|part| scope.spawn(|| batch_grad(model, &mats, &basis, part, None, 0.0)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let loss: f64 = results.iter().map(|r| r.loss).sum();
    let tokens: usize = results.iter().map(|r| r.tokens).sum();
    (if tokens > 0 { loss / tokens as f64 } else { f64::NAN }, tokens)
}

/// Exact-match greedy eval, parallel across tasks. Returns per-family
/// (correct,total) plus sample (family,prompt_tail,expected,got) rows.
pub fn eval_tasks_exact(
    model: &KeimModel,
    tasks: &[Task],
    samples: usize,
) -> (Vec<(String, usize, usize)>, Vec<(String, String, String, String)>) {
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(4);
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
        byfam.into_iter().map(|(f, (ok, tot))| (f, ok, tot)).collect(),
        sample_rows,
    )
}
