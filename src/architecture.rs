use crate::low_rank::{SeededAdapterConfig, MAX_RUNNABLE_ADAPTER_RANK, MAX_RUNNABLE_ADAPTER_SEEDS};
use crate::moslora::MosLoraConfig;
use crate::rma::RmaConfig;
use crate::sulora::SuLoraConfig;
use crate::titans::{TitansConfig, TitansMode};

pub const MAX_RUNNABLE_EMBEDDING_DIM: usize = 8;
pub const MAX_RUNNABLE_HIDDEN_DIM: usize = 16;
pub const MAX_RUNNABLE_READOUT_RANK: usize = 8;
pub const MAX_RUNNABLE_RECURRENCE_LAYERS: usize = 8;
/// Default depthwise kernel width used by the documented LFM2 short-convolution mixer.
pub const DEFAULT_LIV_CONVOLUTION_WIDTH: usize = 3;
/// Bounded per-layer LIV kernel width exposed in the local CPU build.
pub const MIN_LIV_CONVOLUTION_WIDTH: usize = 1;
pub const MAX_LIV_CONVOLUTION_WIDTH: usize = 8;
pub const MIN_RMA_SLOTS: usize = 1;
pub const MAX_RMA_SLOTS: usize = 256;
pub const DEFAULT_RMA_SLOTS: usize = 16;
pub const MIN_TTT_HIDDEN_STATE_RATE_MICROS: u32 = 1_000;
pub const MAX_TTT_HIDDEN_STATE_RATE_MICROS: u32 = 250_000;

/// User-editable initialization for the trainable per-layer Hidden State update rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TttHiddenStateConfig {
    pub inner_learning_rate_micros: u32,
}

impl Default for TttHiddenStateConfig {
    fn default() -> Self {
        Self {
            inner_learning_rate_micros: 50_000,
        }
    }
}

impl TttHiddenStateConfig {
    pub fn validate(self) -> Result<(), String> {
        if !(MIN_TTT_HIDDEN_STATE_RATE_MICROS..=MAX_TTT_HIDDEN_STATE_RATE_MICROS)
            .contains(&self.inner_learning_rate_micros)
        {
            return Err(format!(
                "TTT-E2E Hidden State inner update rate must be between {:.3} and {:.3}.",
                MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
                MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
            ));
        }
        Ok(())
    }
}

/// Eq-friendly per-layer Titans settings carried by the designer/runnable
/// architecture. The full `TitansConfig` contains f32 fields, so the
/// designer surface carries the mode and derives the remaining bounded
/// defaults from `TitansConfig::new(dim)` at initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitansLayerConfig {
    pub mode: TitansMode,
}

impl Default for TitansLayerConfig {
    fn default() -> Self {
        Self {
            mode: TitansMode::Mal,
        }
    }
}

impl TitansLayerConfig {
    pub fn to_titans_config(self, dim: usize) -> TitansConfig {
        let mut config = TitansConfig::new(dim);
        config.mode = self.mode;
        config
    }
}

/// Eq-friendly per-layer RMA settings; write path stays enabled in the
/// designer surface, slot count is the editable knob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmaLayerConfig {
    pub slots: usize,
}

impl Default for RmaLayerConfig {
    fn default() -> Self {
        Self {
            slots: DEFAULT_RMA_SLOTS,
        }
    }
}

impl RmaLayerConfig {
    pub fn validate(self) -> Result<(), String> {
        if !(MIN_RMA_SLOTS..=MAX_RMA_SLOTS).contains(&self.slots) {
            return Err(format!(
                "RMA slot count must be between {MIN_RMA_SLOTS} and {MAX_RMA_SLOTS}."
            ));
        }
        Ok(())
    }

    pub fn to_rma_config(self, dim: usize) -> RmaConfig {
        let mut config = RmaConfig::new(dim);
        config.slots = self.slots;
        config
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunnableMixerKind {
    TanhRnn,
    LivConvolution,
    GatedDeltaNet,
    StateMatrix,
    TttE2eHiddenState,
    Rosa,
    JepaPredictor,
    Titans,
    Rma,
}

/// Runnable residual adapters remain in the editable order; SuLoRA may be inserted at an
/// in-stack recurrence boundary, while the other adapter kinds remain post-stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostStackAdapterKind {
    SeededLegacy,
    Rosa,
    MosLora,
    SuLora,
}

impl PostStackAdapterKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::SeededLegacy => "legacy seeded multi-branch adapter",
            Self::Rosa => "legacy ROSA post-stack adapter",
            Self::MosLora => "MoSLoRA A-W-B adapter",
            Self::SuLora => "SuLoRA routed-subspace adapter",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    MultimodalInputProjection,
    CharacterEmbedding,
    VanillaTanhRnn,
    /// Historical architecture-draft variant only; never offered by the designer or runnable mapper.
    TttE2e,
    Rosa,
    StateMatrix,
    LivConvolution,
    GatedDeltaNet,
    Jepa,
    Titans,
    Rma,
    SubspaceLora,
    SuLora,
    MosLora,
    SeededTernaryReadout,
}

impl LayerKind {
    pub const ALL: [Self; 15] = [
        Self::MultimodalInputProjection,
        Self::CharacterEmbedding,
        Self::VanillaTanhRnn,
        Self::TttE2e,
        Self::Rosa,
        Self::StateMatrix,
        Self::LivConvolution,
        Self::GatedDeltaNet,
        Self::Jepa,
        Self::Titans,
        Self::Rma,
        Self::SubspaceLora,
        Self::SuLora,
        Self::MosLora,
        Self::SeededTernaryReadout,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MultimodalInputProjection => "Unified multimodal input projection",
            Self::CharacterEmbedding => "Character embedding",
            Self::VanillaTanhRnn => "Vanilla tanh RNN",
            Self::TttE2e => "TTT-E2E Hidden State · RWKV-7-inspired",
            Self::Rosa => "ROSA-inspired 1-bit recurrence block",
            Self::StateMatrix => "State Matrix",
            Self::LivConvolution => "LFM2/LIV-inspired causal convolution",
            Self::GatedDeltaNet => "Gated DeltaNet-style recurrence",
            Self::Jepa => "JEPA-inspired latent predictor",
            Self::Titans => "Titans neural long-term memory (MAL)",
            Self::Rma => "RMA · Recurrent Memory Array slot memory",
            Self::SubspaceLora => "Legacy seeded low-rank adapter",
            Self::SuLora => "SuLoRA · routed output-subspace adapter (experimental)",
            Self::MosLora => "MoSLoRA · A-W-B adapter",
            Self::SeededTernaryReadout => {
                "Seed-generated ternary projection with learned readout coefficients; included in staged training."
            }
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::MultimodalInputProjection => {
                "Projects supported image, audio, and video features into the shared recurrence width."
            }
            Self::CharacterEmbedding => {
                "Maps vocabulary items into the bounded learned embedding vectors used by Chimera."
            }
            Self::VanillaTanhRnn => {
                "A compact tanh recurrent layer with trainable input and recurrent projections."
            }
            Self::TttE2e => {
                "TTT-E2E Hidden State is a cooperating recurrence inside Chimera, inspired by RWKV-7-style hidden-state updates; it is not a standalone RWKV layer."
            }
            Self::Rosa => {
                "A project-level ROSA-inspired 1-bit recurrence used at its ordered position in Chimera, with bounded trainable embeddings and input-gradient controls."
            }
            Self::StateMatrix => {
                "Project-defined matrix-valued fast-state recurrence: each sequence starts from a learned square matrix; input-conditioned row/column retention and a gated rank-one write update it, then an input-conditioned query reads it through a learned projection. This clean-room component is inspired at a high level by Mamba 1/2/3 matrix/selective-state ideas, but is not a Mamba model and claims no equation or implementation parity. It uses no pretrained weights or external backend."
            }
            Self::LivConvolution => {
                "A small runnable LFM2/LIV-inspired CPU mixer: bias-free B/C/x projections, B⊙x, causal depthwise convolution, C⊙conv, then output projection. It is not a full LFM2 block."
            }
            Self::GatedDeltaNet => {
                "A bounded clean-room single-head Gated DeltaNet-style recurrence with tanh q/k/v projections, sigmoid decay/write gates, and q/k L2 normalization for new layers. Normalization participates in manual BPTT and bounded support/query meta-gradients. It omits paper-block convolution, output normalization/gating/projection, and chunkwise kernels, so it is not a full Chimera design or optimized DeltaNet."
            }
            Self::Jepa => {
                "JEPA is a first-class Chimera component (kept in the starter stack after Titans and RMA, before the readout). A causal latent predictor: each step predicts a hidden-width state from the previous predicted state and current layer input using a trainable tanh MLP. It runs in inference, trains through BPTT and bounded support/query meta-gradients, and uses the normal outer residual when dimensions match. Ordinary BPTT also carries an auxiliary JEPA objective: the online output at each step is pulled toward the stop-gradient next-step output of an EMA copy of the predictor (decay 0.99, updated after each BPTT step), plus a SIGReg random-projection moment penalty on the online outputs. The support/query meta-gradient path does not include the auxiliary term, and this is still not a full I-JEPA/LeJEPA pretraining objective."
            }
            Self::Titans => {
                "Titans neural long-term memory layer: a two-layer SwiGLU associative MLP memory (seeded ternary base plus trainable low-rank residual) written online by surprise-gated momentum gradient descent with data-dependent forgetting, persistent memory tokens, and exact BPTT/meta-gradients through the write. MAL (Memory as a Layer) is the default integration; MAG (gated mix with the local path) and MAC (concatenation projection) are selectable in the designer — MAG/MAC here are attention-free adaptations, since this stack has no sliding-window attention branch. The layer carries its own residual, so no outer residual is added."
            }
            Self::Rma => {
                "Recurrent Memory Array (RMA) slot memory, as defined in this project: a fixed array of learned-key memory slots addressed by content (softmax over slot keys, constant state independent of sequence length — no growing KV cache), a recurrent controller, least-used-biased gated writes with per-slot learned decay, and a residual read output. It trains through exact BPTT including addressing and slot updates, and carries its own residual, so no outer residual is added."
            }
            Self::SubspaceLora => {
                "A legacy project-defined adapter whose independently initialized low-rank branches add an averaged B(Ah) residual; it is not canonical Subspace-LoRA."
            }
            Self::SuLora => {
                "A bounded clean-room SuLoRA-style residual adapter with a frozen input basis, trainable output subspaces, and a trainable sequence-mean instance router. It can be inserted between recurrence blocks; its hard top-r selection and shared-basis simplifications are project-specific."
            }
            Self::MosLora => {
                "A source-faithful bounded MoSLoRA residual with trainable rank-r A and B factors and a learned r×r mixer W, computing h + (alpha/rank)·B(W(Ah)). A, W and B train in ordinary BPTT and procedural TTT, but this is not a reproduction of pretrained Transformer/PEFT experiments."
            }
            Self::SeededTernaryReadout => {
                "A seed-generated ternary projection with learned readout coefficients, included in staged training."
            }
        }
    }

    pub fn is_in_current_build(self) -> bool {
        matches!(
            self,
            Self::MultimodalInputProjection
                | Self::CharacterEmbedding
                | Self::VanillaTanhRnn
                | Self::TttE2e
                | Self::Rosa
                | Self::StateMatrix
                | Self::LivConvolution
                | Self::GatedDeltaNet
                | Self::Jepa
                | Self::Titans
                | Self::Rma
                | Self::SubspaceLora
                | Self::SuLora
                | Self::MosLora
                | Self::SeededTernaryReadout
        )
    }

    pub fn default_width(self) -> usize {
        match self {
            Self::MultimodalInputProjection | Self::CharacterEmbedding => {
                MAX_RUNNABLE_EMBEDDING_DIM
            }
            Self::VanillaTanhRnn
            | Self::StateMatrix
            | Self::LivConvolution
            | Self::GatedDeltaNet
            | Self::Jepa
            | Self::Titans
            | Self::Rma
            | Self::TttE2e => MAX_RUNNABLE_HIDDEN_DIM,
            Self::SeededTernaryReadout => 4,
            Self::SubspaceLora | Self::SuLora | Self::MosLora => 4,
            Self::Rosa => MAX_RUNNABLE_HIDDEN_DIM,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSpec {
    pub kind: LayerKind,
    pub included_in_design: bool,
    pub width: usize,
    pub lora_rank: usize,
    pub seed_count: usize,
    pub lora_alpha: usize,
    /// Candidate output-subspace count for the distinct SuLoRA adapter.
    pub sulora_expert_count: usize,
    /// Per-layer bounded LIV depthwise-convolution kernel width; ignored for other layer kinds.
    pub liv_convolution_width: usize,
    /// Floor for the ROSA counterfactual input-gradient denominator, in 1e-6s.
    pub rosa_input_gradient_tau_micros: u32,
    pub ttt_hidden_state_config: TttHiddenStateConfig,
    /// Titans integration mode; ignored for other layer kinds.
    pub titans_mode: TitansMode,
    /// RMA slot count; ignored for other layer kinds.
    pub rma_slots: usize,
}

impl LayerSpec {
    pub fn new(kind: LayerKind, included_in_design: bool) -> Self {
        Self {
            kind,
            included_in_design,
            width: kind.default_width(),
            lora_rank: 4,
            lora_alpha: 8,
            sulora_expert_count: 8,
            liv_convolution_width: DEFAULT_LIV_CONVOLUTION_WIDTH,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            ttt_hidden_state_config: TttHiddenStateConfig::default(),
            titans_mode: TitansMode::Mal,
            rma_slots: DEFAULT_RMA_SLOTS,
            seed_count: if kind == LayerKind::SubspaceLora {
                8
            } else {
                0
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnableArchitecture {
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub readout_rank: usize,
    /// First mixer, retained for callers that only display the legacy single-mixer case.
    pub mixer_kind: RunnableMixerKind,
    /// Ordered composition of the currently runnable recurrence layers.
    pub mixer_kinds: Vec<RunnableMixerKind>,
    /// LIV kernel widths aligned with mixer_kinds; non-LIV entries are `None`.
    pub liv_convolution_widths: Vec<Option<usize>>,
    /// Hidden-state inner-update settings aligned with mixer_kinds; other entries are `None`.
    pub ttt_hidden_state_configs: Vec<Option<TttHiddenStateConfig>>,
    /// Titans settings aligned with mixer_kinds; other entries are `None`.
    pub titans_configs: Vec<Option<TitansLayerConfig>>,
    /// RMA settings aligned with mixer_kinds; other entries are `None`.
    pub rma_configs: Vec<Option<RmaLayerConfig>>,
    pub adapter: Option<SeededAdapterConfig>,
    /// Bounded instance-routed SuLoRA-style output-subspace component.
    pub sulora_adapter: Option<SuLoraConfig>,
    /// If present, run SuLoRA after this many recurrent blocks (1-based boundary).
    /// `None` preserves the historical post-stack checkpoint behavior.
    pub sulora_stack_position: Option<usize>,
    /// Source-faithful A-W-B MoSLoRA residual after the recurrence stack.
    pub moslora_adapter: Option<MosLoraConfig>,
    /// Whether to append a legacy checkpoint's bounded ROSA adapter after the mixer stack.
    pub rosa_adapter: bool,
    /// ROSA counterfactual input-gradient floor, in 1e-6s; applies to the ordered ROSA block.
    pub rosa_input_gradient_tau_micros: u32,
    /// Execution order matching included adapter nodes; in-stack SuLoRA keeps its draft position.
    pub adapter_order: Vec<PostStackAdapterKind>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchitectureDraft {
    pub layers: Vec<LayerSpec>,
    pub new_layer_kind: LayerKind,
}

impl ArchitectureDraft {
    /// A compact, fully runnable starter composition for the intended bounded Chimera stack.
    /// New GUI sessions select this draft for staged training; it is still editable.
    /// TTT-E2E Hidden State is an operational recurrence component; the distinct bounded
    /// support/query procedural TTT method remains an optional training/adaptation path.
    pub fn chimera_starter() -> Self {
        let mut embedding = LayerSpec::new(LayerKind::CharacterEmbedding, true);
        embedding.width = 2;

        let mut state_matrix = LayerSpec::new(LayerKind::StateMatrix, true);
        state_matrix.width = 4;

        let mut liv = LayerSpec::new(LayerKind::LivConvolution, true);
        liv.width = 4;

        let mut hidden_state = LayerSpec::new(LayerKind::TttE2e, true);
        hidden_state.width = 4;

        let mut gated_delta = LayerSpec::new(LayerKind::GatedDeltaNet, true);
        gated_delta.width = 4;

        let mut titans = LayerSpec::new(LayerKind::Titans, true);
        titans.width = 4;
        titans.titans_mode = TitansMode::Mal;

        let mut rma = LayerSpec::new(LayerKind::Rma, true);
        rma.width = 4;

        let mut jepa = LayerSpec::new(LayerKind::Jepa, true);
        jepa.width = 4;

        let mut rosa = LayerSpec::new(LayerKind::Rosa, true);
        rosa.width = 4;

        let mut sulora = LayerSpec::new(LayerKind::SuLora, true);
        sulora.lora_rank = 1;
        sulora.sulora_expert_count = 3;
        sulora.lora_alpha = 2;

        let mut readout = LayerSpec::new(LayerKind::SeededTernaryReadout, true);
        readout.width = 2;

        Self {
            layers: vec![
                embedding,
                state_matrix,
                liv,
                hidden_state,
                sulora,
                rosa,
                gated_delta,
                titans,
                rma,
                jepa,
                readout,
            ],
            new_layer_kind: LayerKind::StateMatrix,
        }
    }
}

/// Preserve the legacy minimal draft for API callers and the GUI's explicit reset action.
impl Default for ArchitectureDraft {
    fn default() -> Self {
        Self {
            layers: vec![
                LayerSpec::new(LayerKind::CharacterEmbedding, true),
                LayerSpec::new(LayerKind::VanillaTanhRnn, true),
                LayerSpec::new(LayerKind::SeededTernaryReadout, true),
                LayerSpec::new(LayerKind::SubspaceLora, false),
                LayerSpec::new(LayerKind::MosLora, false),
            ],
            new_layer_kind: LayerKind::LivConvolution,
        }
    }
}

impl ArchitectureDraft {
    pub const MAX_LAYERS: usize = 24;
    pub const MAX_WIDTH: usize = 1024;
    pub const MAX_LORA_RANK: usize = 64;
    pub const MAX_SEEDS_PER_ADAPTER: usize = 4096;
    pub const MAX_RUNNABLE_ADAPTER_RANK: usize = MAX_RUNNABLE_ADAPTER_RANK;
    pub const MAX_RUNNABLE_ADAPTER_SEEDS: usize = MAX_RUNNABLE_ADAPTER_SEEDS;

    pub fn add_layer(&mut self, kind: LayerKind) -> bool {
        if self.layers.len() >= Self::MAX_LAYERS || !LayerKind::ALL.contains(&kind) {
            return false;
        }
        self.layers.push(LayerSpec::new(kind, true));
        true
    }

    pub fn move_layer(&mut self, index: usize, offset: isize) -> bool {
        let Some(destination) = index.checked_add_signed(offset) else {
            return false;
        };
        if index >= self.layers.len() || destination >= self.layers.len() {
            return false;
        }
        self.layers.swap(index, destination);
        true
    }

    pub fn remove_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() {
            return false;
        }
        self.layers.remove(index);
        true
    }

    pub fn included_layers(&self) -> impl Iterator<Item = &LayerSpec> {
        self.layers.iter().filter(|layer| layer.included_in_design)
    }

    /// Return a supported ordered stack. One to eight currently runnable recurrence layers
    /// execute in draft order at a shared hidden width. SuLoRA may be inserted once after any
    /// recurrence block, allowing later blocks to consume its residual; otherwise it retains its
    /// historical post-stack semantics. The legacy seeded and MoSLoRA adapters remain post-stack
    /// and may be ordered with terminal SuLoRA before the readout. Duplicates and other adapter
    /// placements are unsupported. Unimplemented Chimera nodes remain design-only and make the
    /// stack non-runnable.
    pub fn runnable_architecture(&self) -> Option<RunnableArchitecture> {
        let included = self.included_layers().collect::<Vec<_>>();
        if !(3..=Self::MAX_LAYERS).contains(&included.len()) {
            return None;
        }
        let embedding = included[0];
        let readout = included[included.len() - 1];
        if embedding.kind != LayerKind::CharacterEmbedding
            || !(1..=MAX_RUNNABLE_EMBEDDING_DIM).contains(&embedding.width)
            || readout.kind != LayerKind::SeededTernaryReadout
            || !(1..=MAX_RUNNABLE_READOUT_RANK).contains(&readout.width)
        {
            return None;
        }
        let middle = &included[1..included.len() - 1];
        let mut recurrence = Vec::new();
        let mut adapters = Vec::new();
        let mut post_stack_started = false;
        let mut sulora_stack_position = None;
        for layer in middle.iter().copied() {
            match layer.kind {
                LayerKind::VanillaTanhRnn
                | LayerKind::StateMatrix
                | LayerKind::LivConvolution
                | LayerKind::TttE2e
                | LayerKind::GatedDeltaNet
                | LayerKind::Jepa
                | LayerKind::Titans
                | LayerKind::Rma
                | LayerKind::Rosa
                    if !post_stack_started =>
                {
                    recurrence.push(layer)
                }
                LayerKind::SuLora => {
                    if sulora_stack_position.is_some()
                        || adapters
                            .iter()
                            .any(|adapter: &&LayerSpec| adapter.kind == LayerKind::SuLora)
                    {
                        return None;
                    }
                    if !post_stack_started {
                        sulora_stack_position = Some(recurrence.len());
                    }
                    adapters.push(layer);
                }
                LayerKind::SubspaceLora | LayerKind::MosLora => {
                    post_stack_started = true;
                    adapters.push(layer);
                }
                _ => return None,
            }
        }
        if recurrence.iter().any(|layer| {
            matches!(
                layer.kind,
                LayerKind::SubspaceLora | LayerKind::MosLora | LayerKind::SuLora
            )
        }) || adapters.iter().any(|layer| {
            !matches!(
                layer.kind,
                LayerKind::SubspaceLora | LayerKind::MosLora | LayerKind::SuLora
            )
        }) {
            return None;
        }
        let adapter_order = adapters
            .iter()
            .map(|layer| match layer.kind {
                LayerKind::SubspaceLora => Some(PostStackAdapterKind::SeededLegacy),
                LayerKind::MosLora => Some(PostStackAdapterKind::MosLora),
                LayerKind::SuLora => Some(PostStackAdapterKind::SuLora),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        if adapter_order
            .iter()
            .enumerate()
            .any(|(index, kind)| adapter_order[..index].contains(kind))
        {
            return None;
        }
        if recurrence.is_empty()
            || recurrence.len() > MAX_RUNNABLE_RECURRENCE_LAYERS
            || recurrence
                .iter()
                .filter(|layer| layer.kind == LayerKind::Rosa)
                .count()
                > 1
        {
            return None;
        }
        let hidden_dim = recurrence[0].width;
        if !(1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&hidden_dim)
            || (matches!(
                recurrence[0].kind,
                LayerKind::Rosa | LayerKind::Titans | LayerKind::Rma
            ) && embedding.width != hidden_dim)
            || recurrence.iter().any(|layer| {
                layer.width != hidden_dim
                    || (layer.kind == LayerKind::LivConvolution
                        && !(MIN_LIV_CONVOLUTION_WIDTH..=MAX_LIV_CONVOLUTION_WIDTH)
                            .contains(&layer.liv_convolution_width))
                    || (layer.kind == LayerKind::TttE2e
                        && layer.ttt_hidden_state_config.validate().is_err())
                    || (layer.kind == LayerKind::Rma
                        && RmaLayerConfig {
                            slots: layer.rma_slots,
                        }
                        .validate()
                        .is_err())
                    || (layer.kind == LayerKind::Rosa
                        && !(crate::rosa::MIN_ROSA_INPUT_GRADIENT_TAU_MICROS
                            ..=crate::rosa::MAX_ROSA_INPUT_GRADIENT_TAU_MICROS)
                            .contains(&layer.rosa_input_gradient_tau_micros))
                    || !matches!(
                        layer.kind,
                        LayerKind::VanillaTanhRnn
                            | LayerKind::StateMatrix
                            | LayerKind::LivConvolution
                            | LayerKind::TttE2e
                            | LayerKind::GatedDeltaNet
                            | LayerKind::Jepa
                            | LayerKind::Titans
                            | LayerKind::Rma
                            | LayerKind::Rosa
                    )
            })
        {
            return None;
        }
        let mixer_kinds = recurrence
            .iter()
            .map(|layer| match layer.kind {
                LayerKind::VanillaTanhRnn => Some(RunnableMixerKind::TanhRnn),
                LayerKind::StateMatrix => Some(RunnableMixerKind::StateMatrix),
                LayerKind::LivConvolution => Some(RunnableMixerKind::LivConvolution),
                LayerKind::GatedDeltaNet => Some(RunnableMixerKind::GatedDeltaNet),
                LayerKind::TttE2e => Some(RunnableMixerKind::TttE2eHiddenState),
                LayerKind::Rosa => Some(RunnableMixerKind::Rosa),
                LayerKind::Jepa => Some(RunnableMixerKind::JepaPredictor),
                LayerKind::Titans => Some(RunnableMixerKind::Titans),
                LayerKind::Rma => Some(RunnableMixerKind::Rma),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let liv_convolution_widths = recurrence
            .iter()
            .map(|layer| {
                (layer.kind == LayerKind::LivConvolution).then_some(layer.liv_convolution_width)
            })
            .collect::<Vec<_>>();
        let ttt_hidden_state_configs = recurrence
            .iter()
            .map(|layer| (layer.kind == LayerKind::TttE2e).then_some(layer.ttt_hidden_state_config))
            .collect::<Vec<_>>();
        let titans_configs = recurrence
            .iter()
            .map(|layer| {
                (layer.kind == LayerKind::Titans).then_some(TitansLayerConfig {
                    mode: layer.titans_mode,
                })
            })
            .collect::<Vec<_>>();
        let rma_configs = recurrence
            .iter()
            .map(|layer| {
                (layer.kind == LayerKind::Rma).then_some(RmaLayerConfig {
                    slots: layer.rma_slots,
                })
            })
            .collect::<Vec<_>>();
        let adapter = if let Some(layer) = adapters
            .iter()
            .find(|layer| layer.kind == LayerKind::SubspaceLora)
        {
            let config = SeededAdapterConfig {
                rank: layer.lora_rank,
                seed_count: layer.seed_count,
            };
            config.validate_for(hidden_dim).ok()?;
            Some(config)
        } else {
            None
        };
        let moslora_adapter = adapters
            .iter()
            .find(|layer| layer.kind == LayerKind::MosLora)
            .map(|layer| MosLoraConfig {
                rank: layer.lora_rank,
                alpha: layer.lora_alpha,
            });
        let sulora_adapter = adapters
            .iter()
            .find(|layer| layer.kind == LayerKind::SuLora)
            .map(|layer| SuLoraConfig {
                rank: layer.lora_rank,
                expert_count: layer.sulora_expert_count,
                alpha: layer.lora_alpha,
            });
        if let Some(config) = moslora_adapter {
            config.validate_for(hidden_dim).ok()?;
        }
        if let Some(config) = sulora_adapter {
            config.validate_for(hidden_dim).ok()?;
        }
        if sulora_stack_position.is_some_and(|position| position == 0) {
            return None;
        }
        let rosa_adapter = adapter_order.contains(&PostStackAdapterKind::Rosa);
        let rosa_input_gradient_tau_micros = recurrence
            .iter()
            .find(|layer| layer.kind == LayerKind::Rosa)
            .map_or(
                crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
                |layer| layer.rosa_input_gradient_tau_micros,
            );
        let has_rosa_recurrence = recurrence.iter().any(|layer| layer.kind == LayerKind::Rosa);
        if (rosa_adapter || has_rosa_recurrence) && hidden_dim > crate::rosa::MAX_ROSA_CHANNELS {
            return None;
        }
        if (rosa_adapter || has_rosa_recurrence)
            && !(crate::rosa::MIN_ROSA_INPUT_GRADIENT_TAU_MICROS
                ..=crate::rosa::MAX_ROSA_INPUT_GRADIENT_TAU_MICROS)
                .contains(&rosa_input_gradient_tau_micros)
        {
            return None;
        }
        Some(RunnableArchitecture {
            embedding_dim: embedding.width,
            hidden_dim,
            readout_rank: readout.width,
            mixer_kind: *mixer_kinds.first()?,
            mixer_kinds,
            liv_convolution_widths,
            ttt_hidden_state_configs,
            titans_configs,
            rma_configs,
            adapter,
            sulora_adapter,
            sulora_stack_position,
            moslora_adapter,
            rosa_adapter,
            rosa_input_gradient_tau_micros,
            adapter_order,
        })
    }

    /// Backward-compatible shape view; includes designs with a runnable adapter as well.
    pub fn runnable_shape(&self) -> Option<(usize, usize, usize)> {
        self.runnable_architecture()
            .map(|shape| (shape.embedding_dim, shape.hidden_dim, shape.readout_rank))
    }

    #[cfg(test)]
    pub fn matches_current_build(&self) -> bool {
        self.runnable_architecture().is_some()
    }

    pub fn total_included_lora_seeds(&self) -> usize {
        self.included_layers()
            .filter(|layer| layer.kind == LayerKind::SubspaceLora)
            .map(|layer| layer.seed_count.min(Self::MAX_SEEDS_PER_ADAPTER))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ArchitectureDraft, LayerKind, PostStackAdapterKind, SuLoraConfig, TttHiddenStateConfig,
        MAX_RUNNABLE_HIDDEN_DIM,
    };
    use crate::low_rank::SeededAdapterConfig;

    #[test]
    fn default_draft_matches_runnable_embedding_rnn_readout_stack() {
        let draft = ArchitectureDraft::default();
        assert!(draft.matches_current_build());
        assert_eq!(draft.runnable_shape(), Some((8, 16, 4)));
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.mixer_kind, super::RunnableMixerKind::TanhRnn);
        assert_eq!(runnable.adapter, None);
        assert_eq!(runnable.moslora_adapter, None);
        assert!(!runnable.rosa_adapter);
        assert_eq!(draft.total_included_lora_seeds(), 0);
    }

    #[test]
    fn liv_convolution_replaces_tanh_in_the_same_runnable_slot() {
        let mut draft = ArchitectureDraft::default();
        draft.layers[1].kind = LayerKind::LivConvolution;
        draft.layers[1].width = 8;
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.hidden_dim, 8);
        assert_eq!(
            runnable.mixer_kind,
            super::RunnableMixerKind::LivConvolution
        );
        assert_eq!(runnable.liv_convolution_widths, vec![Some(3)]);
        draft.layers[1].liv_convolution_width = 5;
        assert_eq!(
            draft
                .runnable_architecture()
                .unwrap()
                .liv_convolution_widths,
            vec![Some(5)]
        );
        draft.layers[1].liv_convolution_width = super::MAX_LIV_CONVOLUTION_WIDTH + 1;
        assert_eq!(draft.runnable_architecture(), None);
        assert!(LayerKind::LivConvolution.is_in_current_build());
    }

    #[test]
    fn supported_width_changes_remain_runnable_and_out_of_range_widths_do_not() {
        let mut draft = ArchitectureDraft::default();
        draft.layers[0].width = 6;
        draft.layers[1].width = 12;
        draft.layers[2].width = 3;
        assert_eq!(draft.runnable_shape(), Some((6, 12, 3)));
        draft.layers[1].width = MAX_RUNNABLE_HIDDEN_DIM + 1;
        assert_eq!(draft.runnable_shape(), None);
    }

    #[test]
    fn included_adapter_is_executable_only_in_the_valid_order_and_shape() {
        let mut draft = ArchitectureDraft::default();
        let adapter_index = 3;
        draft.layers[adapter_index].included_in_design = true;
        assert_eq!(draft.runnable_architecture(), None);
        assert!(draft.move_layer(adapter_index, -1));
        let shape = draft.runnable_architecture().unwrap();
        assert_eq!(
            shape.adapter,
            Some(SeededAdapterConfig {
                rank: 4,
                seed_count: 8
            })
        );

        assert!(draft.move_layer(2, 1));
        assert_eq!(draft.runnable_architecture(), None);
        assert!(draft.move_layer(3, -1));
        draft.layers[2].lora_rank = 9;
        assert_eq!(draft.runnable_architecture(), None);
        draft.layers[2].lora_rank = 4;
        draft.layers[2].seed_count = ArchitectureDraft::MAX_RUNNABLE_ADAPTER_SEEDS + 1;
        assert_eq!(draft.runnable_architecture(), None);
    }

    #[test]
    fn rosa_is_an_ordered_recurrence_block_distinct_from_post_stack_adapters() {
        use super::LayerSpec;

        let mut draft = ArchitectureDraft::default();
        draft.layers[3].kind = LayerKind::Rosa;
        draft.layers[3].included_in_design = true;
        draft.layers[3].width = super::MAX_RUNNABLE_HIDDEN_DIM;
        draft.layers[3].rosa_input_gradient_tau_micros = 2_500;
        assert!(draft.move_layer(3, -1));
        let runnable = draft.runnable_architecture().unwrap();
        assert!(!runnable.rosa_adapter);
        assert_eq!(runnable.rosa_input_gradient_tau_micros, 2_500);
        assert_eq!(runnable.adapter, None);
        assert_eq!(
            runnable.mixer_kinds,
            vec![
                super::RunnableMixerKind::TanhRnn,
                super::RunnableMixerKind::Rosa,
            ]
        );
        assert!(LayerKind::Rosa.is_in_current_build());
        assert!(LayerKind::Rosa.description().contains("ordered position"));

        draft.layers[2].rosa_input_gradient_tau_micros =
            crate::rosa::MAX_ROSA_INPUT_GRADIENT_TAU_MICROS + 1;
        assert_eq!(draft.runnable_architecture(), None);
        draft.layers[2].rosa_input_gradient_tau_micros = 2_500;

        draft
            .layers
            .insert(3, LayerSpec::new(LayerKind::SubspaceLora, true));
        assert_eq!(
            draft.runnable_architecture().unwrap().adapter_order,
            vec![super::PostStackAdapterKind::SeededLegacy]
        );
        assert!(draft.move_layer(2, -1));
        assert_eq!(draft.runnable_architecture(), None);
    }

    #[test]
    fn moslora_is_a_distinct_runnable_adapter_with_trainable_rank_and_alpha_config() {
        use super::LayerSpec;
        use crate::moslora::MosLoraConfig;

        let mut draft = ArchitectureDraft::default();
        draft.layers[3] = LayerSpec::new(LayerKind::MosLora, true);
        draft.layers[3].lora_rank = 3;
        draft.layers[3].lora_alpha = 6;
        assert!(draft.move_layer(3, -1));
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.adapter, None);
        assert_eq!(
            runnable.moslora_adapter,
            Some(MosLoraConfig { rank: 3, alpha: 6 })
        );
        assert!(!runnable.rosa_adapter);
        assert!(LayerKind::MosLora.is_in_current_build());
        assert!(LayerKind::MosLora.description().contains("A, W and B"));

        draft.layers[2].lora_alpha = 0;
        assert_eq!(draft.runnable_architecture(), None);
        draft.layers[2].lora_alpha = 6;
        draft.layers[2].lora_rank = 9;
        assert_eq!(draft.runnable_architecture(), None);
        draft.layers[2].lora_rank = 3;
        draft
            .layers
            .insert(3, LayerSpec::new(LayerKind::SubspaceLora, true));
        assert_eq!(
            draft.runnable_architecture().unwrap().adapter_order,
            vec![
                super::PostStackAdapterKind::MosLora,
                super::PostStackAdapterKind::SeededLegacy,
            ]
        );
    }

    #[test]
    fn all_post_stack_adapters_compose_once_in_editable_order_before_readout() {
        use super::{LayerSpec, PostStackAdapterKind};

        let mut legacy = LayerSpec::new(LayerKind::SubspaceLora, true);
        legacy.lora_rank = 2;
        legacy.seed_count = 3;
        let mut moslora = LayerSpec::new(LayerKind::MosLora, true);
        moslora.lora_rank = 3;
        moslora.lora_alpha = 6;
        let draft = ArchitectureDraft {
            layers: vec![
                LayerSpec::new(LayerKind::CharacterEmbedding, true),
                LayerSpec::new(LayerKind::VanillaTanhRnn, true),
                LayerSpec::new(LayerKind::Rosa, true),
                moslora,
                legacy,
                LayerSpec::new(LayerKind::SuLora, true),
                LayerSpec::new(LayerKind::SeededTernaryReadout, true),
            ],
            new_layer_kind: LayerKind::VanillaTanhRnn,
        };
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(
            runnable.adapter_order,
            vec![
                PostStackAdapterKind::MosLora,
                PostStackAdapterKind::SeededLegacy,
                PostStackAdapterKind::SuLora,
            ]
        );
        assert!(runnable.adapter.is_some());
        assert!(runnable.moslora_adapter.is_some());
        assert!(runnable.sulora_adapter.is_some());
        assert!(!runnable.rosa_adapter);

        let mut duplicate = draft;
        duplicate
            .layers
            .insert(3, LayerSpec::new(LayerKind::Rosa, true));
        assert_eq!(duplicate.runnable_architecture(), None);
    }

    #[test]
    fn design_only_layer_or_changed_order_is_not_runnable() {
        let mut draft = ArchitectureDraft::default();
        assert!(draft.move_layer(1, 1));
        assert!(!draft.matches_current_build());
        assert!(draft.move_layer(2, -1));
        assert!(draft.matches_current_build());
        assert!(draft.add_layer(LayerKind::TttE2e));
        assert!(!draft.matches_current_build());
        assert!(draft.remove_layer(5));
        assert!(draft.matches_current_build());
    }

    #[test]
    fn ttt_hidden_state_is_a_current_runnable_component() {
        assert!(LayerKind::TttE2e.is_in_current_build());
        assert_eq!(LayerKind::TttE2e.default_width(), MAX_RUNNABLE_HIDDEN_DIM);
        assert!(LayerKind::TttE2e.label().contains("RWKV-7-inspired"));
        assert!(LayerKind::TttE2e
            .description()
            .contains("not a standalone RWKV layer"));
        let draft = ArchitectureDraft::chimera_starter();
        let runnable = draft.runnable_architecture().expect("starter is runnable");
        assert!(runnable
            .mixer_kinds
            .contains(&super::RunnableMixerKind::TttE2eHiddenState));
    }

    #[test]
    fn gated_delta_projected_recurrence_is_runnable_but_not_the_full_layer_stack() {
        let mut draft = ArchitectureDraft::default();
        draft.layers[1].kind = LayerKind::GatedDeltaNet;
        assert_eq!(
            draft.runnable_architecture().unwrap().mixer_kind,
            super::RunnableMixerKind::GatedDeltaNet
        );
        assert!(LayerKind::GatedDeltaNet.is_in_current_build());
        assert!(LayerKind::GatedDeltaNet
            .description()
            .contains("manual BPTT"));
        assert!(LayerKind::GatedDeltaNet
            .description()
            .contains("full Chimera design"));
    }

    #[test]
    fn state_matrix_is_a_project_defined_chimera_recurrence_not_a_mamba_model() {
        assert!(LayerKind::StateMatrix.is_in_current_build());
        assert_eq!(LayerKind::StateMatrix.label(), "State Matrix");
        assert!(LayerKind::StateMatrix
            .description()
            .contains("matrix-valued fast-state recurrence"));
        assert!(LayerKind::StateMatrix
            .description()
            .contains("not a Mamba model"));
        let mut draft = ArchitectureDraft::default();
        draft.layers[1].kind = LayerKind::StateMatrix;
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.mixer_kind, super::RunnableMixerKind::StateMatrix);
    }

    #[test]
    fn included_multimodal_frontend_is_visible_but_blocks_text_only_training() {
        let mut draft = ArchitectureDraft::default();
        assert!(draft.add_layer(LayerKind::MultimodalInputProjection));
        assert_eq!(draft.runnable_architecture(), None);
        assert!(LayerKind::MultimodalInputProjection.is_in_current_build());
    }

    #[test]
    fn adapter_seed_budget_counts_only_included_lora_design_nodes() {
        let mut draft = ArchitectureDraft::default();
        assert_eq!(draft.total_included_lora_seeds(), 0);
        let lora = draft
            .layers
            .iter_mut()
            .find(|layer| layer.kind == LayerKind::SubspaceLora)
            .unwrap();
        lora.included_in_design = true;
        lora.seed_count = 19;
        assert_eq!(draft.total_included_lora_seeds(), 19);
        assert!(!draft.matches_current_build());
    }

    #[test]
    fn layer_count_is_bounded_and_reordering_rejects_invalid_indices() {
        let mut draft = ArchitectureDraft::default();
        for _ in 0..ArchitectureDraft::MAX_LAYERS - draft.layers.len() {
            assert!(draft.add_layer(LayerKind::GatedDeltaNet));
        }
        assert!(!draft.add_layer(LayerKind::Rosa));
        assert!(!draft.move_layer(0, -1));
        assert!(!draft.move_layer(draft.layers.len() - 1, 1));
        assert!(!draft.remove_layer(draft.layers.len()));
    }

    #[test]
    fn supported_recurrence_stack_preserves_order_and_requires_a_shared_width() {
        use super::{LayerSpec, RunnableMixerKind};

        let draft = ArchitectureDraft {
            layers: vec![
                LayerSpec::new(LayerKind::CharacterEmbedding, true),
                LayerSpec::new(LayerKind::VanillaTanhRnn, true),
                LayerSpec::new(LayerKind::StateMatrix, true),
                LayerSpec::new(LayerKind::LivConvolution, true),
                LayerSpec::new(LayerKind::GatedDeltaNet, true),
                LayerSpec::new(LayerKind::SeededTernaryReadout, true),
            ],
            new_layer_kind: LayerKind::VanillaTanhRnn,
        };
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(
            runnable.mixer_kinds,
            vec![
                RunnableMixerKind::TanhRnn,
                RunnableMixerKind::StateMatrix,
                RunnableMixerKind::LivConvolution,
                RunnableMixerKind::GatedDeltaNet,
            ]
        );
        assert_eq!(runnable.mixer_kind, RunnableMixerKind::TanhRnn);
        assert!(runnable
            .mixer_kinds
            .iter()
            .all(|kind| *kind == RunnableMixerKind::TanhRnn
                || *kind == RunnableMixerKind::StateMatrix
                || *kind == RunnableMixerKind::LivConvolution
                || *kind == RunnableMixerKind::GatedDeltaNet));

        let mut mismatched = draft;
        mismatched.layers[2].width -= 1;
        assert_eq!(mismatched.runnable_architecture(), None);
    }

    #[test]
    fn recurrence_stack_accepts_eight_blocks_but_rejects_nine_and_unimplemented_layers() {
        use super::{LayerSpec, RunnableMixerKind, MAX_RUNNABLE_RECURRENCE_LAYERS};

        let mut layers = vec![LayerSpec::new(LayerKind::CharacterEmbedding, true)];
        let kinds = [
            LayerKind::VanillaTanhRnn,
            LayerKind::StateMatrix,
            LayerKind::LivConvolution,
            LayerKind::GatedDeltaNet,
        ];
        for index in 0..MAX_RUNNABLE_RECURRENCE_LAYERS {
            layers.push(LayerSpec::new(kinds[index % kinds.len()], true));
        }
        layers.push(LayerSpec::new(LayerKind::SeededTernaryReadout, true));
        let mut draft = ArchitectureDraft {
            layers,
            new_layer_kind: LayerKind::VanillaTanhRnn,
        };
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.mixer_kinds.len(), MAX_RUNNABLE_RECURRENCE_LAYERS);
        assert_eq!(runnable.mixer_kinds[0], RunnableMixerKind::TanhRnn);
        draft.layers.insert(
            draft.layers.len() - 1,
            LayerSpec::new(LayerKind::GatedDeltaNet, true),
        );
        assert_eq!(draft.runnable_architecture(), None);
        let final_recurrence_index = draft.layers.len() - 2;
        draft.layers[final_recurrence_index].kind = LayerKind::TttE2e;
        assert_eq!(draft.runnable_architecture(), None);
    }

    #[test]
    fn sulora_is_distinct_and_runnable_as_an_ordered_bounded_adapter() {
        use super::LayerSpec;

        assert_eq!(
            LayerKind::SuLora.label(),
            "SuLoRA · routed output-subspace adapter (experimental)"
        );
        assert!(LayerKind::SuLora
            .description()
            .contains("sequence-mean instance router"));
        assert!(LayerKind::SuLora.is_in_current_build());
        let mut draft = ArchitectureDraft::default();
        draft
            .layers
            .insert(2, LayerSpec::new(LayerKind::SuLora, true));
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.adapter_order, vec![PostStackAdapterKind::SuLora]);
        assert_eq!(runnable.sulora_stack_position, Some(1));
        assert_eq!(
            runnable.sulora_adapter,
            Some(SuLoraConfig {
                rank: 4,
                expert_count: 8,
                alpha: 8,
            })
        );
        assert!(draft.layers[2].kind != LayerKind::SubspaceLora);

        let mut interleaved = draft.clone();
        interleaved
            .layers
            .insert(3, LayerSpec::new(LayerKind::VanillaTanhRnn, true));
        let interleaved = interleaved.runnable_architecture().unwrap();
        assert_eq!(
            interleaved.mixer_kinds,
            vec![
                super::RunnableMixerKind::TanhRnn,
                super::RunnableMixerKind::TanhRnn,
            ]
        );
        assert_eq!(interleaved.sulora_stack_position, Some(1));

        draft.layers[2].lora_rank = 0;
        assert_eq!(draft.runnable_architecture(), None);
    }

    #[test]
    fn titans_and_rma_are_runnable_recurrence_layers_with_mode_and_slot_plumbing() {
        use super::{LayerSpec, RunnableMixerKind};

        // Titans as an additional layer: mode plumbing survives the mapper.
        let mut draft = ArchitectureDraft::default();
        draft.layers[1].kind = LayerKind::Titans;
        draft.layers[1].titans_mode = crate::titans::TitansMode::Mac;
        // First-layer Titans consumes embedding-width inputs, so the
        // embedding width must equal the hidden width.
        assert_eq!(draft.runnable_architecture(), None);
        draft.layers[0].width = draft.layers[1].width.min(super::MAX_RUNNABLE_EMBEDDING_DIM);
        draft.layers[1].width = draft.layers[0].width;
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(runnable.mixer_kind, RunnableMixerKind::Titans);
        assert_eq!(
            runnable.titans_configs,
            vec![Some(super::TitansLayerConfig {
                mode: crate::titans::TitansMode::Mac,
            })]
        );
        assert_eq!(runnable.rma_configs, vec![None]);

        // RMA slot validation.
        let mut draft = ArchitectureDraft {
            layers: vec![
                LayerSpec::new(LayerKind::CharacterEmbedding, true),
                LayerSpec::new(LayerKind::VanillaTanhRnn, true),
                LayerSpec::new(LayerKind::Rma, true),
                LayerSpec::new(LayerKind::SeededTernaryReadout, true),
            ],
            new_layer_kind: LayerKind::Rma,
        };
        draft.layers[2].rma_slots = 24;
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(
            runnable.mixer_kinds,
            vec![RunnableMixerKind::TanhRnn, RunnableMixerKind::Rma]
        );
        assert_eq!(
            runnable.rma_configs,
            vec![None, Some(super::RmaLayerConfig { slots: 24 })]
        );
        draft.layers[2].rma_slots = 0;
        assert_eq!(draft.runnable_architecture(), None);
        draft.layers[2].rma_slots = super::MAX_RMA_SLOTS + 1;
        assert_eq!(draft.runnable_architecture(), None);
    }

    #[test]
    fn chimera_starter_uses_only_selectable_components_and_maps_to_training() {
        let draft = ArchitectureDraft::chimera_starter();
        let runnable = draft.runnable_architecture().unwrap();
        assert_eq!(
            runnable.mixer_kinds,
            vec![
                super::RunnableMixerKind::StateMatrix,
                super::RunnableMixerKind::LivConvolution,
                super::RunnableMixerKind::TttE2eHiddenState,
                super::RunnableMixerKind::Rosa,
                super::RunnableMixerKind::GatedDeltaNet,
                super::RunnableMixerKind::Titans,
                super::RunnableMixerKind::Rma,
                super::RunnableMixerKind::JepaPredictor,
            ]
        );
        assert_eq!(
            runnable.liv_convolution_widths,
            vec![None, Some(3), None, None, None, None, None, None]
        );
        assert_eq!(
            runnable.titans_configs[5],
            Some(super::TitansLayerConfig {
                mode: crate::titans::TitansMode::Mal,
            })
        );
        assert!(runnable
            .titans_configs
            .iter()
            .enumerate()
            .all(|(index, config)| config.is_some() == (index == 5)));
        assert_eq!(
            runnable.rma_configs[6],
            Some(super::RmaLayerConfig {
                slots: super::DEFAULT_RMA_SLOTS,
            })
        );
        assert!(runnable
            .rma_configs
            .iter()
            .enumerate()
            .all(|(index, config)| config.is_some() == (index == 6)));
        assert_eq!(
            runnable.mixer_kinds.len(),
            super::MAX_RUNNABLE_RECURRENCE_LAYERS
        );
        assert_eq!(
            runnable.ttt_hidden_state_configs[2],
            Some(TttHiddenStateConfig::default())
        );
        assert_eq!(runnable.adapter_order, vec![PostStackAdapterKind::SuLora]);
        assert_eq!(runnable.sulora_stack_position, Some(3));
        assert!(!runnable.rosa_adapter);
        assert_eq!(runnable.sulora_adapter.as_ref().unwrap().rank, 1);
        assert!(draft
            .included_layers()
            .any(|layer| layer.kind == LayerKind::TttE2e));
        assert!(draft
            .included_layers()
            .any(|layer| layer.kind == LayerKind::Jepa));
        assert!(draft
            .included_layers()
            .any(|layer| layer.kind == LayerKind::Titans));
        assert!(draft
            .included_layers()
            .any(|layer| layer.kind == LayerKind::Rma));
        assert!(LayerKind::Titans.is_in_current_build());
        assert!(LayerKind::Rma.is_in_current_build());
        assert_eq!(LayerKind::Titans.default_width(), MAX_RUNNABLE_HIDDEN_DIM);
        assert_eq!(LayerKind::Rma.default_width(), MAX_RUNNABLE_HIDDEN_DIM);
        assert!(LayerKind::ALL.contains(&LayerKind::Titans));
        assert!(LayerKind::ALL.contains(&LayerKind::Rma));

        let training = crate::training::RecurrentCompositionConfig::from(&runnable);
        assert_eq!(training.mixer_kinds, runnable.mixer_kinds);
        assert_eq!(
            training.liv_convolution_widths,
            runnable.liv_convolution_widths
        );
        assert_eq!(training.titans_configs, runnable.titans_configs);
        assert_eq!(training.rma_configs, runnable.rma_configs);
        assert_eq!(training.adapter_order, runnable.adapter_order);
        assert_eq!(training.sulora_adapter, runnable.sulora_adapter);
        assert_eq!(training.rosa_adapter, runnable.rosa_adapter);
    }
}
