use crate::architecture::{
    PostStackAdapterKind, RmaLayerConfig, RunnableArchitecture, RunnableMixerKind,
    TitansLayerConfig, TttHiddenStateConfig, DEFAULT_LIV_CONVOLUTION_WIDTH,
    MAX_LIV_CONVOLUTION_WIDTH, MAX_RUNNABLE_EMBEDDING_DIM, MAX_RUNNABLE_HIDDEN_DIM,
    MAX_RUNNABLE_READOUT_RANK, MIN_LIV_CONVOLUTION_WIDTH,
};
use crate::gated_delta::{GatedDeltaForwardCache, GatedDeltaMixer};
use crate::jepa::StatePredictor;
use crate::low_rank::{SeededAdapterConfig, SeededAdapterGradients, SeededLowRankAdapter};
use crate::media_input::{decode_local_audio_pcm, decode_local_video};
use crate::moslora::{MosLoraAdapter, MosLoraConfig, MosLoraForwardCache, MosLoraGradients};
use crate::multimodal::{
    project_audio_pcm, project_local_image, project_local_media_parts, project_sampled_video,
    InputModality, ProjectedMultimodalInput, SampledVideoFrame, AUDIO_SAMPLE_RATE_HZ,
    MAX_MULTIMODAL_PARTS, MAX_MULTIMODAL_TOKENS,
};
use crate::procedural::{
    mix64, ReadoutTensorRecipe, ReconstructionPlan, WeightScheme, RNN_PROJECTION_SEED_SALT,
};
use crate::rma::{RmaForwardCache, RmaMixer};
use crate::rosa::{RosaForwardCache, RosaGradients, RosaInspiredAdapter, MAX_ROSA_SEQUENCE_STEPS};
use crate::state_matrix::{StateMatrixForwardCache, StateMatrixMixer};
use crate::sulora::{SuLoraAdapter, SuLoraConfig, SuLoraForwardCache, SuLoraGradients};
use crate::titans::{TitansForwardCache, TitansMemory};
use crate::tokenizer::BpeTokenizer;
use crate::ttt_hidden_state::{TttHiddenStateForwardCache, TttHiddenStateMixer};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const MAX_CORPUS_BYTES: usize = 1024 * 1024;
const MAX_CORPUS_FILES: usize = 128;
const MAX_CORPUS_DIRECTORIES: usize = 64;
const MAX_CORPUS_ENTRIES_PER_DIRECTORY: usize = 256;
const MAX_CORPUS_DIRECTORY_SCAN_ENTRIES: usize = 4096;
const MAX_CORPUS_DEPTH: usize = 8;
const MAX_VOCAB: usize = 32;
pub(crate) const MAX_TOKEN_VOCABULARY_SIZE: usize = 128;
pub(crate) const MAX_TOKEN_CONTEXT_LENGTH: usize = 128;
const MAX_SUPERVISED_JSONL_BYTES: usize = 1024 * 1024;
const MAX_SUPERVISED_CONVERSATIONS: usize = 512;
const MIN_SUPERVISED_CONVERSATIONS: usize = 10;
const MAX_SUPERVISED_MESSAGES_PER_CONVERSATION: usize = 32;
const MAX_SUPERVISED_MESSAGE_CHARS: usize = 4096;
const MAX_SUPERVISED_CONVERSATION_CHARS: usize = 16 * 1024;
const MAX_SUPERVISED_PROMPT_CHARS: usize = 16 * 1024;
const MAX_SUPERVISED_RESPONSE_CHARS: usize = 8192;
const MAX_SUPERVISED_EXPANDED_CHARS: usize = 4 * 1024 * 1024;
const MAX_SUPERVISED_GENERATION_EVALUATION_CASES: usize = 32;
const MAX_SUPERVISED_GENERATION_EVALUATION_CHARS: usize = 512;
const MAX_TANH_RNN_BUDGETED_PREDICTION_BATCH: usize = 64;
const BASIS_RANK: usize = 4;
const MAX_VERSIONED_CHECKPOINTS: usize = 10_000;
const MAX_VERSION_SCAN_ENTRIES: usize = 20_000;
const MAX_EXAMPLES_PER_SPLIT: usize = 12_000;
const MAX_CHECKPOINT_BYTES: usize = 256 * 1024;
const CONTEXT_BUCKET_COUNT: usize = 256;
const MAX_CONTEXT_LENGTH: usize = 8;
const RECURRENT_EMBEDDING_DIM: usize = MAX_RUNNABLE_EMBEDDING_DIM;
const RECURRENT_HIDDEN_DIM: usize = MAX_RUNNABLE_HIDDEN_DIM;
const MAX_RECURRENT_PARAMETER_COUNT: usize = 16_384;
const MAX_MEDIA_PROJECTOR_ABS_WEIGHT: f32 = 4.0;
const LIV_MEDIA_SUMMARY_SCALE: f32 = 0.08;
const MAX_MEDIA_PAIR_MANIFEST_BYTES: usize = 1024 * 1024;
const MAX_MEDIA_TEXT_PAIRS: usize = 32;
const MAX_MEDIA_PAIR_PROMPT_CHARS: usize = 1024;
const MAX_MEDIA_PAIR_TARGET_CHARS: usize = 4096;
const MAX_MEDIA_PAIR_TOTAL_TARGET_CHARS: usize = 8192;
pub const MAX_MEDIA_PARTS_PER_EXAMPLE: usize = MAX_MULTIMODAL_PARTS;
/// Weight of the auxiliary JEPA latent-prediction loss (online output vs
/// stop-gradient EMA next-step target) inside ordinary BPTT.
pub const JEPA_AUXILIARY_LOSS_WEIGHT: f32 = 0.5;
/// Weight of the SIGReg random-projection moment penalty on JEPA online
/// outputs inside ordinary BPTT.
pub const JEPA_SIGREG_LOSS_WEIGHT: f32 = 0.01;
/// EMA decay for the JEPA target predictor copy, updated after each
/// ordinary BPTT step that trains a JEPA layer.
pub const JEPA_EMA_DECAY: f32 = 0.99;
const JEPA_SIGREG_PROJECTIONS: usize = 16;
const JEPA_SIGREG_SEED: u64 = 0x4a45_5041_5349_4752;

#[derive(Debug, Clone)]
pub struct TrainingProgress {
    pub epoch: usize,
    pub epochs: usize,
    pub train_loss: f32,
    pub validation_loss: f32,
    pub validation_accuracy_percent: f32,
    pub elapsed_seconds: f64,
    pub training_examples_per_second: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairedMediaManifestEntry {
    /// Ordered local files whose projected tokens form one shared conditioning stream.
    pub media_paths: Vec<PathBuf>,
    pub prompt: String,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PairedMediaExample {
    pub media_paths: Vec<PathBuf>,
    pub prompt: String,
    pub target: String,
    pub projected_media: ProjectedMultimodalInput,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PairedMediaProgress {
    pub epoch: usize,
    pub epochs: usize,
    pub target_updates: usize,
    pub loss: f32,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
pub struct PairedMediaTrainingReport {
    pub model: SeededContextModel,
    pub pairs: usize,
    pub target_characters: usize,
    pub epochs_completed: usize,
    pub cancelled: bool,
    pub initial_loss: f32,
    pub final_loss: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeededContextModel {
    pub seed: u64,
    pub rank: usize,
    pub context_length: usize,
    pub context_buckets: usize,
    pub vocabulary: Vec<String>,
    /// `None` preserves legacy character-level behavior; `Some` carries the bounded BPE merges.
    pub tokenizer: Option<BpeTokenizer>,
    pub coefficients: Vec<f32>,
    pub bias: Vec<f32>,
    /// Enables bounded full-parameter procedural TTT-E2E-inspired adaptation/meta-training.
    pub ttt_e2e: bool,
    pub recurrent: Option<DifferentiableRecurrentMixer>,
    /// Learned per-modality affine maps over the existing deterministic seed-derived features.
    /// `None` means the backward-compatible identity map.
    pub media_projectors: Option<TrainableMediaProjectors>,
}

/// Payload-only accounting for the active model's procedural readout and learned tensors.
/// It excludes vocabulary/metadata, checkpoint encoding, runtime state, and process memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedWeightStorageProfile {
    /// Bytes occupied by the single u64 seed used for readout reconstruction.
    pub seed_payload_bytes: usize,
    /// Distinct ternary values addressable across the full logical readout basis.
    pub generated_readout_trits: usize,
    /// Equivalent size if those trits were packed five per byte by the lab's toy codec.
    pub readout_packed_ternary_equivalent_bytes: usize,
    /// Equivalent size if those ternary values were materialized as f32 values.
    pub readout_dense_f32_equivalent_bytes: usize,
    /// Number of additional tanh-RNN projection weights reconstructed from layer seeds.
    pub generated_tanh_rnn_projection_weights: usize,
    /// Dense f32 equivalent for the seed-reconstructed tanh-RNN projection matrices.
    pub tanh_rnn_projection_dense_f32_equivalent_bytes: usize,
    /// Seed bytes for the compact tanh-RNN projection generators.
    pub tanh_rnn_projection_seed_bytes: usize,
    /// Stored f32 payload for trainable low-rank residual factors on compact projections.
    pub tanh_rnn_projection_residual_f32_bytes: usize,
    /// Seed + residual factor payload, excluding object/JSON/checkpoint metadata.
    pub tanh_rnn_projection_compact_payload_bytes: usize,
    /// Stored f32 payload for learned readout coefficients and output bias.
    pub learned_readout_f32_bytes: usize,
    /// Stored f32 payload for embeddings, recurrence, adapters, and media projectors.
    pub learned_other_f32_bytes: usize,
    /// Total stored f32 payload for all learned scalar parameters.
    pub learned_total_f32_bytes: usize,
}

impl SeedWeightStorageProfile {
    /// Raw readout/layer seeds plus stored learned f32 values, excluding encoded metadata and runtime.
    pub fn raw_stored_model_payload_bytes(&self) -> usize {
        self.seed_payload_bytes
            .saturating_add(self.tanh_rnn_projection_seed_bytes)
            .saturating_add(self.learned_total_f32_bytes)
    }
}

/// Combined view of procedural-seed reconstruction and stored learned payloads.
#[derive(Debug, Clone)]
pub struct ProceduralStorageReport {
    pub manifest: crate::procedural::ProceduralReconstructionManifest,
    pub storage_profile: SeedWeightStorageProfile,
    /// Stored seed bytes attributed by the manifest (matches storage-profile seed totals).
    pub procedural_seed_payload_bytes: usize,
    /// Dense f32 equivalent if all manifest-described procedural tensors were materialized.
    pub procedural_dense_f32_equivalent_bytes: usize,
    /// Packed bytes where a compact codec applies; dense equivalent for continuous seed-only bases.
    pub procedural_packed_or_dense_bytes: usize,
}

impl ProceduralStorageReport {
    pub fn from_model(model: &SeededContextModel) -> Self {
        let manifest = model.procedural_manifest();
        debug_assert!(
            manifest.validate().is_ok(),
            "procedural manifest must validate"
        );
        let storage_profile = model.seed_weight_storage_profile();
        debug_assert_eq!(
            manifest.total_seed_payload_bytes(),
            storage_profile
                .seed_payload_bytes
                .saturating_add(storage_profile.tanh_rnn_projection_seed_bytes),
            "manifest seed bytes should match storage-profile seed totals"
        );
        Self {
            procedural_seed_payload_bytes: manifest.total_seed_payload_bytes(),
            procedural_dense_f32_equivalent_bytes: manifest.total_dense_f32_equivalent_bytes(),
            procedural_packed_or_dense_bytes: manifest.total_packed_bytes(),
            manifest,
            storage_profile,
        }
    }

    /// Stored learned floats plus residual factors (same basis as `SeedWeightStorageProfile`).
    pub fn learned_total_f32_bytes(&self) -> usize {
        self.storage_profile.learned_total_f32_bytes
    }

    /// Seeds + learned f32 payload, excluding encoded metadata/runtime.
    pub fn raw_stored_model_payload_bytes(&self) -> usize {
        self.storage_profile.raw_stored_model_payload_bytes()
    }
}

/// Fixed synthetic token-prefix timing for an adapter-free stack of tanh-RNN layers.
/// Prefixes grow only until the context fills; timing excludes sampling and does not represent
/// held-out generation quality or device throughput.
#[derive(Debug, Clone, PartialEq)]
pub struct IncrementalTanhRnnGenerationBenchmark {
    pub contexts: usize,
    pub iterations: usize,
    pub prompt_tokens: usize,
    pub generated_tokens_per_context: usize,
    /// Transient dense payload for generated compact projections; zero for dense models.
    pub projection_cache_f32_bytes: usize,
    /// One-time compact projection-cache build time, excluded from the timed token batches.
    pub projection_cache_build_milliseconds: f64,
    /// Payload bytes for per-layer recurrent activations and the final readout vector.
    pub state_f32_bytes: usize,
    pub full_recompute_elapsed_milliseconds: f64,
    pub incremental_elapsed_milliseconds: f64,
    pub full_recompute_tokens_per_second: f64,
    pub incremental_tokens_per_second: f64,
    pub maximum_probability_difference: f32,
}

/// Benchmark-only alternative that regenerates compact tanh-RNN projection scalars at each multiply
/// instead of retaining a dense transient matrix cache. It saves projection-cache payload but repeats
/// PRNG and residual-factor computation; measured only for adapter-free all-tanh-RNN stacks and
/// capped at eight iterations to keep this expensive diagnostic bounded.
#[derive(Debug, Clone, PartialEq)]
pub struct TanhRnnProjectionRegenerationBenchmark {
    pub contexts: usize,
    pub iterations: usize,
    pub elapsed_milliseconds: f64,
    pub contexts_per_second: f64,
    /// Dense generated-projection cache retained by this path; currently always zero.
    pub transient_projection_cache_f32_bytes: usize,
    /// f32 payload for per-layer recurrent activations and final readout; excludes scratch/metadata.
    pub recurrent_state_f32_bytes: usize,
    /// Maximum output-probability difference from cached compact inference on the same contexts.
    pub maximum_probability_difference: f32,
}

/// The compact-projection execution path selected by a projection-cache payload budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TanhRnnProjectionGenerationStrategy {
    /// Materialize all seeded matrices once per inference request; generation reuses them across tokens.
    Cached,
    /// Cache only the seeded matrices that fit, regenerating the rest at each multiply.
    PartiallyCached,
    /// Regenerate all seeded scalars at each multiply; uses more compute and no dense projection cache.
    OnDemand,
}

/// A no-materialization estimate of the cache path selected for a compact tanh-RNN model.
/// This can be queried before inference to inspect the whole-layer subset, payload, and heuristic
/// reconstruction work trade-off; it is not a peak-memory forecast.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TanhRnnProjectionCacheBudgetEstimate {
    pub strategy: TanhRnnProjectionGenerationStrategy,
    pub projection_cache_budget_bytes: usize,
    /// Dense f32-equivalent payload if every seeded projection were materialized.
    pub estimated_full_projection_cache_f32_bytes: usize,
    /// Payload selected by the planner; whole-layer selection may leave some budget unused.
    pub selected_projection_cache_f32_bytes: usize,
    pub cached_projection_layers: usize,
    /// Zero-based execution-order indices of the seeded projection layers selected for caching.
    pub cached_projection_layer_indices: Vec<usize>,
    /// Heuristic total reconstruction work per recurrent step (not FLOPs or measured latency).
    pub estimated_projection_reconstruction_work_units_per_step: usize,
    /// Heuristic work not regenerated each step because the selected layers are cached.
    /// This excludes one-time cache construction.
    pub estimated_projection_reconstruction_work_units_avoided_per_step: usize,
}

/// Result of generation routed by a caller-specified dense projection-cache payload budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TanhRnnProjectionBudgetedGeneration {
    pub text: String,
    pub strategy: TanhRnnProjectionGenerationStrategy,
    /// Dense f32-equivalent payload for all compact projections if fully cached.
    /// This excludes allocator metadata, activations, scratch, and other process memory.
    pub estimated_cached_projection_f32_bytes: usize,
    /// Projection-cache f32 payload actually selected by the budget; excludes metadata/activations.
    pub selected_projection_cache_f32_bytes: usize,
    /// Number of seeded layers materialized in the selected request-local cache.
    pub cached_projection_layers: usize,
    /// Zero-based execution-order indices of cached projections; the primary tanh-RNN layer is 0.
    pub cached_projection_layer_indices: Vec<usize>,
    /// Heuristic (projection scalar count × (residual rank + 1)) across seeded projections per step.
    /// These units are not FLOPs or measured latency and exclude one-time cache construction.
    pub estimated_projection_reconstruction_work_units_per_step: usize,
    /// Portion not regenerated per step after selected projections have been cached.
    pub estimated_projection_reconstruction_work_units_avoided_per_step: usize,
    /// Caller budget for the projection-cache f32 payload only, not a peak-memory limit.
    pub projection_cache_budget_bytes: usize,
}

/// Result of next-token prediction routed by a caller-specified projection-cache payload budget.
#[derive(Debug, Clone, PartialEq)]
pub struct TanhRnnProjectionBudgetedPrediction {
    pub predictions: Vec<(String, f32)>,
    pub strategy: TanhRnnProjectionGenerationStrategy,
    /// Dense f32-equivalent payload for all compact projections if fully materialized.
    /// This excludes allocator metadata, activations, scratch, and other process memory.
    pub estimated_cached_projection_f32_bytes: usize,
    /// Projection-cache f32 payload actually selected by the budget; excludes metadata/activations.
    pub selected_projection_cache_f32_bytes: usize,
    /// Number of seeded layers materialized in the selected inference cache.
    pub cached_projection_layers: usize,
    /// Zero-based execution-order indices of cached projections; the primary tanh-RNN layer is 0.
    pub cached_projection_layer_indices: Vec<usize>,
    /// Heuristic (projection scalar count × (residual rank + 1)) across seeded projections per step.
    /// These units are not FLOPs or measured latency and exclude one-time cache construction.
    pub estimated_projection_reconstruction_work_units_per_step: usize,
    /// Portion not regenerated per step after selected projections have been cached.
    pub estimated_projection_reconstruction_work_units_avoided_per_step: usize,
    /// Caller budget for the projection-cache f32 payload only, not a peak-memory limit.
    pub projection_cache_budget_bytes: usize,
}

/// CPU microbenchmark from one trained compact model and its dense materialization. Timing uses
/// deterministic vocabulary-derived windows and the normal bounded prompt-adaptation path; paired
/// batches rotate which parameterization runs first to reduce coarse order bias. When TTT is
/// disabled, compact inference reuses one generated-base cache across contexts; its build cost and
/// memory are reported. Eligible all-tanh-RNN models also measure per-multiply seeded reconstruction
/// without a dense cache, plus fixed-prefix incremental-state reuse. The parameterizations can
/// adapt differently. These are not held-out throughput or target-device claims.
#[derive(Debug, Clone, PartialEq)]
pub struct TanhRnnProjectionInferenceBenchmark {
    pub contexts: usize,
    pub iterations: usize,
    /// Dense f32 projection matrices retained during compact inference; with TTT this is per context.
    pub compact_transient_projection_cache_f32_bytes: usize,
    /// Whether compact inference can reuse one generated-base cache across contexts/tokens.
    pub compact_projection_cache_reused_across_contexts: bool,
    /// One-time CPU time to reconstruct matrices for a reusable cache; zero when TTT prevents reuse.
    pub compact_projection_cache_build_milliseconds: f64,
    pub compact_elapsed_milliseconds: f64,
    pub dense_elapsed_milliseconds: f64,
    pub compact_contexts_per_second: f64,
    pub dense_contexts_per_second: f64,
    pub maximum_base_probability_difference: f32,
    /// Present only for context length >1 and an all-tanh-RNN stack without adapters or TTT.
    pub incremental_generation: Option<IncrementalTanhRnnGenerationBenchmark>,
    /// Per-multiply compact projection reconstruction; absent for unsupported mixer/adaptation paths.
    pub on_demand_projection_reconstruction: Option<TanhRnnProjectionRegenerationBenchmark>,
}

/// CPU timing and parity diagnostic for one all-tanh-RNN projection-cache budget.
/// Per-context timings exclude cache construction; full-reference and selected-budget build times
/// are reported separately. Whole-layer planning time is separate from selected-cache
/// materialization; break-even estimates count both as budgeted-path setup cost. Selected payload
/// excludes the benchmark's full-cache reference and is not a peak process-memory estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct TanhRnnProjectionCacheBudgetBenchmark {
    pub contexts: usize,
    pub iterations: usize,
    pub strategy: TanhRnnProjectionGenerationStrategy,
    pub projection_cache_budget_bytes: usize,
    pub estimated_full_projection_cache_f32_bytes: usize,
    pub selected_projection_cache_f32_bytes: usize,
    pub cached_projection_layers: usize,
    pub cached_projection_layer_indices: Vec<usize>,
    /// Time to select the budgeted whole-layer subset; excludes matrix materialization.
    pub budget_plan_milliseconds: f64,
    /// One-time construction time for the full-cache reference (shared with budget path if full).
    pub full_cache_build_milliseconds: f64,
    /// One-time materialization time for the selected budget cache; zero for on-demand execution.
    pub budgeted_cache_build_milliseconds: f64,
    /// Full-cache reference and selected-budget inference times; both exclude cache construction.
    pub full_cache_elapsed_milliseconds: f64,
    pub budgeted_elapsed_milliseconds: f64,
    pub full_cache_contexts_per_second: f64,
    pub budgeted_contexts_per_second: f64,
    /// Estimated fixed-context count for full-cache execution to repay its extra setup cost,
    /// counting budget planning plus selected-cache construction, when reuse is slower in this sample.
    pub full_cache_build_break_even_contexts: Option<f64>,
    /// Incremental recurrent state only; excludes the projection cache and allocator overhead.
    pub recurrent_state_f32_bytes: usize,
    /// Maximum probability difference from the full-cache reference on the fixed contexts.
    pub maximum_probability_difference: f32,
    /// Heuristic work score across seeded projections per recurrent step.
    pub estimated_projection_reconstruction_work_units_per_step: usize,
    /// Heuristic units not regenerated per step after the selected cache has been built.
    pub estimated_projection_reconstruction_work_units_avoided_per_step: usize,
}

/// One point in the fixed 0%, 25%, 50%, 75%, and 100% cache-budget CPU sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct TanhRnnProjectionCacheBudgetSweepPoint {
    pub budget_percent: usize,
    pub benchmark: TanhRnnProjectionCacheBudgetBenchmark,
}

/// Bounded comparison of cache-budget strategies at five percentages of the dense f32 payload.
/// Timings are local CPU diagnostics; budgets and selected payloads exclude runtime memory.
#[derive(Debug, Clone, PartialEq)]
pub struct TanhRnnProjectionCacheBudgetSweep {
    pub iterations: usize,
    pub points: Vec<TanhRnnProjectionCacheBudgetSweepPoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainableMediaProjectors {
    pub embedding_dim: usize,
    pub image: Vec<f32>,
    pub audio: Vec<f32>,
    pub video: Vec<f32>,
}

impl TrainableMediaProjectors {
    fn identity(embedding_dim: usize) -> Self {
        let mut identity = vec![0.0; embedding_dim * embedding_dim];
        for index in 0..embedding_dim {
            identity[index * embedding_dim + index] = 1.0;
        }
        Self {
            embedding_dim,
            image: identity.clone(),
            audio: identity.clone(),
            video: identity,
        }
    }

    fn matrix(&self, modality: InputModality) -> &[f32] {
        match modality {
            InputModality::ImagePatch => &self.image,
            InputModality::AudioChunk => &self.audio,
            InputModality::VideoFramePatch => &self.video,
        }
    }

    fn matrix_mut(&mut self, modality: InputModality) -> &mut [f32] {
        match modality {
            InputModality::ImagePatch => &mut self.image,
            InputModality::AudioChunk => &mut self.audio,
            InputModality::VideoFramePatch => &mut self.video,
        }
    }

    fn transform(&self, modality: InputModality, input: &[f32]) -> Vec<f32> {
        let matrix = self.matrix(modality);
        (0..self.embedding_dim)
            .map(|output| {
                matrix[output * self.embedding_dim..(output + 1) * self.embedding_dim]
                    .iter()
                    .zip(input)
                    .map(|(weight, value)| weight * value)
                    .sum()
            })
            .collect()
    }

    fn validate(&self, expected_dim: usize) -> Result<(), String> {
        let matrix_len = expected_dim.saturating_mul(expected_dim);
        if self.embedding_dim != expected_dim
            || self.image.len() != matrix_len
            || self.audio.len() != matrix_len
            || self.video.len() != matrix_len
            || self
                .image
                .iter()
                .chain(&self.audio)
                .chain(&self.video)
                .any(|value| !value.is_finite() || value.abs() > MAX_MEDIA_PROJECTOR_ABS_WEIGHT)
        {
            return Err(
                "Checkpoint media projector shape or bounded values failed validation.".into(),
            );
        }
        Ok(())
    }
}

/// Optional storage experiment for tanh-RNN matrices. Dense storage remains the default.
/// Compact layers retain a layer-local seed and trainable low-rank residuals; each sequence
/// forward reconstructs the matrices once into a transient f32 cache and reuses it across steps.
/// This reduces repeated PRNG work but temporarily uses the dense projection payload during a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TanhRnnProjectionMode {
    Dense,
    SeededLowRankResidual { residual_rank: usize },
}

impl Default for TanhRnnProjectionMode {
    fn default() -> Self {
        Self::Dense
    }
}

/// Seed-regenerated tanh-RNN input/recurrent matrices plus trainable low-rank residuals.
/// The deterministic base is never optimized; BPTT and support/query TTT update the factors.
#[derive(Debug, Clone, PartialEq)]
pub struct SeededTanhRnnProjection {
    pub generator_version: u8,
    pub seed: u64,
    pub residual_rank: usize,
    /// Hidden-by-rank factor for the input projection.
    pub input_left: Vec<f32>,
    /// Rank-by-input factor for the input projection.
    pub input_right: Vec<f32>,
    /// Hidden-by-rank factor for the recurrent projection.
    pub recurrent_left: Vec<f32>,
    /// Rank-by-hidden factor for the recurrent projection.
    pub recurrent_right: Vec<f32>,
}

#[derive(Debug, Clone)]
struct MaterializedTanhRnnProjection {
    input_weights: Vec<f32>,
    recurrent_weights: Vec<f32>,
}

#[derive(Debug)]
struct RecurrentTanhRnnInferenceCache {
    layers: Vec<Option<MaterializedTanhRnnProjection>>,
}

#[derive(Clone, Copy)]
struct TanhRnnProjectionCacheCandidate<'a> {
    layer_index: usize,
    projection: &'a SeededTanhRnnProjection,
    input_dim: usize,
    hidden_dim: usize,
    payload_bytes: usize,
    estimated_reconstruction_work_units: usize,
}

fn tanh_rnn_projection_cache_candidate<'a>(
    layer_index: usize,
    projection: Option<&'a SeededTanhRnnProjection>,
    input_dim: usize,
    hidden_dim: usize,
) -> Option<TanhRnnProjectionCacheCandidate<'a>> {
    let projection = projection?;
    let projection_weight_count = hidden_dim
        .saturating_mul(input_dim)
        .saturating_add(hidden_dim.saturating_mul(hidden_dim));
    Some(TanhRnnProjectionCacheCandidate {
        layer_index,
        projection,
        input_dim,
        hidden_dim,
        payload_bytes: projection_weight_count.saturating_mul(std::mem::size_of::<f32>()),
        // One counter-PRNG base value plus the low-rank residual factor terms per scalar.
        estimated_reconstruction_work_units: projection_weight_count
            .saturating_mul(projection.residual_rank.saturating_add(1)),
    })
}

fn tanh_rnn_projection_cache_candidates<'a>(
    model: &'a SeededContextModel,
) -> Option<Vec<TanhRnnProjectionCacheCandidate<'a>>> {
    if model.ttt_e2e {
        return None;
    }
    let mixer = model.recurrent.as_ref()?;
    let mut candidates = Vec::with_capacity(mixer.additional_layers.len() + 1);
    candidates.extend(tanh_rnn_projection_cache_candidate(
        0,
        mixer.seeded_tanh_projection.as_ref(),
        mixer.embedding_dim,
        mixer.hidden_dim,
    ));
    for (index, layer) in mixer.additional_layers.iter().enumerate() {
        candidates.extend(tanh_rnn_projection_cache_candidate(
            index + 1,
            layer.seeded_tanh_projection.as_ref(),
            layer.input_dim,
            layer.hidden_dim,
        ));
    }
    Some(candidates)
}

fn select_tanh_rnn_projection_cache_budget<'a>(
    model: &'a SeededContextModel,
    payload_budget_bytes: usize,
) -> Option<(
    Vec<TanhRnnProjectionCacheCandidate<'a>>,
    TanhRnnProjectionCacheBudgetEstimate,
)> {
    let candidates = tanh_rnn_projection_cache_candidates(model)?;
    let estimated_full_projection_cache_f32_bytes = candidates
        .iter()
        .map(|candidate| candidate.payload_bytes)
        .fold(0usize, usize::saturating_add);
    let estimated_projection_reconstruction_work_units_per_step = candidates
        .iter()
        .map(|candidate| candidate.estimated_reconstruction_work_units)
        .fold(0usize, usize::saturating_add);
    // The full set dominates every subset on avoided work, so a large budget needs no subset scan.
    if estimated_full_projection_cache_f32_bytes > 0
        && payload_budget_bytes >= estimated_full_projection_cache_f32_bytes
    {
        let cached_projection_layer_indices = candidates
            .iter()
            .map(|candidate| candidate.layer_index)
            .collect::<Vec<_>>();
        let estimate = TanhRnnProjectionCacheBudgetEstimate {
            strategy: TanhRnnProjectionGenerationStrategy::Cached,
            projection_cache_budget_bytes: payload_budget_bytes,
            estimated_full_projection_cache_f32_bytes,
            selected_projection_cache_f32_bytes: estimated_full_projection_cache_f32_bytes,
            cached_projection_layers: cached_projection_layer_indices.len(),
            cached_projection_layer_indices,
            estimated_projection_reconstruction_work_units_per_step,
            estimated_projection_reconstruction_work_units_avoided_per_step:
                estimated_projection_reconstruction_work_units_per_step,
        };
        return Some((candidates, estimate));
    }

    // The architecture bounds this to eight layers, so exhaustive subset selection is small.
    let subset_count = 1usize.checked_shl(candidates.len() as u32)?;
    let mut best_mask = 0usize;
    let mut best_payload_bytes = 0usize;
    let mut best_reconstruction_work_units = 0usize;
    for mask in 0..subset_count {
        let mut payload_bytes = 0usize;
        let mut reconstruction_work_units = 0usize;
        let mut fits_budget = true;
        for (index, candidate) in candidates.iter().enumerate() {
            if mask & (1usize << index) == 0 {
                continue;
            }
            payload_bytes = payload_bytes.saturating_add(candidate.payload_bytes);
            if payload_bytes > payload_budget_bytes {
                fits_budget = false;
                break;
            }
            reconstruction_work_units = reconstruction_work_units
                .saturating_add(candidate.estimated_reconstruction_work_units);
        }
        if !fits_budget {
            continue;
        }
        // Equal savings prefer less payload, then the lower mask for deterministic ties.
        let improves_selection = reconstruction_work_units > best_reconstruction_work_units
            || (reconstruction_work_units == best_reconstruction_work_units
                && payload_bytes < best_payload_bytes)
            || (reconstruction_work_units == best_reconstruction_work_units
                && payload_bytes == best_payload_bytes
                && mask < best_mask);
        if improves_selection {
            best_mask = mask;
            best_payload_bytes = payload_bytes;
            best_reconstruction_work_units = reconstruction_work_units;
        }
    }

    let cached_projection_layer_indices = candidates
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            (best_mask & (1usize << index) != 0).then_some(candidate.layer_index)
        })
        .collect::<Vec<_>>();
    let strategy = if best_payload_bytes == 0 {
        TanhRnnProjectionGenerationStrategy::OnDemand
    } else if best_payload_bytes == estimated_full_projection_cache_f32_bytes {
        TanhRnnProjectionGenerationStrategy::Cached
    } else {
        TanhRnnProjectionGenerationStrategy::PartiallyCached
    };
    let estimate = TanhRnnProjectionCacheBudgetEstimate {
        strategy,
        projection_cache_budget_bytes: payload_budget_bytes,
        estimated_full_projection_cache_f32_bytes,
        selected_projection_cache_f32_bytes: best_payload_bytes,
        cached_projection_layers: cached_projection_layer_indices.len(),
        cached_projection_layer_indices,
        estimated_projection_reconstruction_work_units_per_step,
        estimated_projection_reconstruction_work_units_avoided_per_step:
            best_reconstruction_work_units,
    };
    Some((candidates, estimate))
}

impl RecurrentTanhRnnInferenceCache {
    fn from_model(model: &SeededContextModel) -> Option<Self> {
        let candidates = tanh_rnn_projection_cache_candidates(model)?;
        let selected_layer_indices = candidates
            .iter()
            .map(|candidate| candidate.layer_index)
            .collect::<Vec<_>>();
        Self::from_selected_candidates(model, &candidates, &selected_layer_indices)
    }

    fn from_model_with_payload_budget(
        model: &SeededContextModel,
        payload_budget_bytes: usize,
    ) -> Option<Self> {
        let (candidates, estimate) =
            select_tanh_rnn_projection_cache_budget(model, payload_budget_bytes)?;
        Self::from_selected_candidates(
            model,
            &candidates,
            &estimate.cached_projection_layer_indices,
        )
    }

    fn from_selected_candidates(
        model: &SeededContextModel,
        candidates: &[TanhRnnProjectionCacheCandidate<'_>],
        selected_layer_indices: &[usize],
    ) -> Option<Self> {
        if model.ttt_e2e || selected_layer_indices.is_empty() {
            return None;
        }
        let mixer = model.recurrent.as_ref()?;
        let mut layers = (0..mixer.additional_layers.len() + 1)
            .map(|_| None)
            .collect::<Vec<Option<MaterializedTanhRnnProjection>>>();
        for candidate in candidates {
            if selected_layer_indices.contains(&candidate.layer_index) {
                layers[candidate.layer_index] = Some(
                    candidate
                        .projection
                        .materialize_weights(candidate.input_dim, candidate.hidden_dim),
                );
            }
        }
        Some(Self { layers })
    }

    fn layer(&self, index: usize) -> Option<&MaterializedTanhRnnProjection> {
        self.layers.get(index).and_then(Option::as_ref)
    }

    fn f32_payload_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|layer| {
                layer
                    .input_weights
                    .len()
                    .saturating_add(layer.recurrent_weights.len())
            })
            .fold(0usize, usize::saturating_add)
            .saturating_mul(std::mem::size_of::<f32>())
    }
}

struct TanhRnnProjectionCacheBudgetPlan {
    estimate: TanhRnnProjectionCacheBudgetEstimate,
    projection_cache: Option<RecurrentTanhRnnInferenceCache>,
}

#[derive(Debug, Clone)]
struct TanhRnnGenerationState {
    previous_activations: Vec<Vec<f32>>,
    readout_hidden: Vec<f32>,
}

impl TanhRnnGenerationState {
    fn from_context(
        model: &SeededContextModel,
        context_ids: &[usize],
        projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
    ) -> Option<Self> {
        if !supports_incremental_tanh_rnn_generation(model) {
            return None;
        }
        let mixer = model.recurrent.as_ref()?;
        let mut previous_activations = Vec::with_capacity(mixer.additional_layers.len() + 1);
        previous_activations.push(vec![0.0; mixer.hidden_dim]);
        previous_activations.extend(
            mixer
                .additional_layers
                .iter()
                .map(|layer| vec![0.0; layer.hidden_dim]),
        );
        let final_hidden_dim = mixer
            .additional_layers
            .last()
            .map_or(mixer.hidden_dim, |layer| layer.hidden_dim);
        let mut state = Self {
            previous_activations,
            readout_hidden: vec![0.0; final_hidden_dim],
        };
        for token in context_ids {
            state.advance(model, *token, projection_cache);
        }
        Some(state)
    }

    fn advance(
        &mut self,
        model: &SeededContextModel,
        token_id: usize,
        projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
    ) {
        let mixer = model
            .recurrent
            .as_ref()
            .expect("eligible incremental generation requires recurrent parameters");
        let embedding_start = token_id * mixer.embedding_dim;
        let mut layer_input =
            mixer.embeddings[embedding_start..embedding_start + mixer.embedding_dim].to_vec();
        let mut next_activations = Vec::with_capacity(self.previous_activations.len());

        for (layer_index, previous_activation) in self.previous_activations.iter().enumerate() {
            let (
                input_dim,
                hidden_dim,
                input_weights,
                recurrent_weights,
                hidden_bias,
                regenerated_projection,
            ) = if layer_index == 0 {
                let projection = projection_cache.and_then(|cache| cache.layer(0));
                (
                    mixer.embedding_dim,
                    mixer.hidden_dim,
                    projection.map_or(mixer.input_weights.as_slice(), |cache| {
                        cache.input_weights.as_slice()
                    }),
                    projection.map_or(mixer.recurrent_weights.as_slice(), |cache| {
                        cache.recurrent_weights.as_slice()
                    }),
                    mixer.hidden_bias.as_slice(),
                    if projection.is_none() {
                        mixer.seeded_tanh_projection.as_ref()
                    } else {
                        None
                    },
                )
            } else {
                let layer = &mixer.additional_layers[layer_index - 1];
                let projection = projection_cache.and_then(|cache| cache.layer(layer_index));
                (
                    layer.input_dim,
                    layer.hidden_dim,
                    projection.map_or(layer.input_weights.as_slice(), |cache| {
                        cache.input_weights.as_slice()
                    }),
                    projection.map_or(layer.recurrent_weights.as_slice(), |cache| {
                        cache.recurrent_weights.as_slice()
                    }),
                    layer.hidden_bias.as_slice(),
                    if projection.is_none() {
                        layer.seeded_tanh_projection.as_ref()
                    } else {
                        None
                    },
                )
            };
            let activation = if let Some(projection) = regenerated_projection {
                tanh_recurrent_step_with_regenerated_projection(
                    projection,
                    input_dim,
                    hidden_dim,
                    hidden_bias,
                    previous_activation,
                    &layer_input,
                )
            } else {
                tanh_recurrent_step(
                    input_dim,
                    hidden_dim,
                    input_weights,
                    recurrent_weights,
                    hidden_bias,
                    previous_activation,
                    &layer_input,
                )
            };
            let mut layer_output = activation.clone();
            if input_dim == hidden_dim {
                for (value, residual) in layer_output.iter_mut().zip(&layer_input) {
                    *value += residual;
                }
            }
            next_activations.push(activation);
            layer_input = layer_output;
        }

        self.previous_activations = next_activations;
        self.readout_hidden = layer_input;
    }

    fn probabilities(&self, model: &SeededContextModel, context_id: usize) -> Vec<f32> {
        let mut probabilities =
            recurrent_readout_logits(model, context_id, &self.readout_hidden, None);
        softmax_in_place(&mut probabilities);
        probabilities
    }

    fn f32_payload_bytes(&self) -> usize {
        self.previous_activations
            .iter()
            .map(|activation| activation.len())
            .fold(self.readout_hidden.len(), usize::saturating_add)
            .saturating_mul(std::mem::size_of::<f32>())
    }
}

fn validate_on_demand_tanh_rnn_projection_support(
    model: &SeededContextModel,
) -> Result<(), String> {
    if model
        .seed_weight_storage_profile()
        .generated_tanh_rnn_projection_weights
        == 0
    {
        return Err(
            "On-demand tanh-RNN projection execution requires a compact seeded-projection checkpoint."
                .into(),
        );
    }
    if !supports_incremental_tanh_rnn_generation(model) {
        return Err(
            "On-demand tanh-RNN projection execution requires an adapter-free all-tanh-RNN stack without TTT."
                .into(),
        );
    }
    Ok(())
}

fn plan_tanh_rnn_projection_cache_budget(
    model: &SeededContextModel,
    projection_cache_budget_bytes: usize,
) -> TanhRnnProjectionCacheBudgetPlan {
    let (candidates, estimate) =
        select_tanh_rnn_projection_cache_budget(model, projection_cache_budget_bytes)
            .expect("eligible compact tanh-RNN model must admit a bounded cache plan");
    let projection_cache = RecurrentTanhRnnInferenceCache::from_selected_candidates(
        model,
        &candidates,
        &estimate.cached_projection_layer_indices,
    );
    debug_assert_eq!(
        projection_cache
            .as_ref()
            .map_or(0, RecurrentTanhRnnInferenceCache::f32_payload_bytes),
        estimate.selected_projection_cache_f32_bytes
    );
    TanhRnnProjectionCacheBudgetPlan {
        estimate,
        projection_cache,
    }
}

fn supports_incremental_tanh_rnn_generation(model: &SeededContextModel) -> bool {
    if model.ttt_e2e {
        return false;
    }
    let Some(mixer) = model.recurrent.as_ref() else {
        return false;
    };
    mixer.mixer_kind == RunnableMixerKind::TanhRnn
        && mixer
            .additional_layers
            .iter()
            .all(|layer| layer.mixer_kind == RunnableMixerKind::TanhRnn)
        && mixer.adapter_order.is_empty()
        && mixer.sulora_stack_position.is_none()
        && mixer.adapter.is_none()
        && mixer.moslora_adapter.is_none()
        && mixer.rosa_adapter.is_none()
        && mixer.sulora_adapter.is_none()
}

impl SeededTanhRnnProjection {
    pub fn parameter_count(&self) -> usize {
        self.input_left.len()
            + self.input_right.len()
            + self.recurrent_left.len()
            + self.recurrent_right.len()
    }

    pub(crate) fn parameters(&self) -> impl Iterator<Item = &f32> {
        self.input_left
            .iter()
            .chain(&self.input_right)
            .chain(&self.recurrent_left)
            .chain(&self.recurrent_right)
    }

    fn parameters_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.input_left
            .iter_mut()
            .chain(&mut self.input_right)
            .chain(&mut self.recurrent_left)
            .chain(&mut self.recurrent_right)
    }

    fn validate(&self, input_dim: usize, hidden_dim: usize) -> bool {
        (1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&self.residual_rank)
            && self.generator_version == 1
            && self.input_left.len() == hidden_dim * self.residual_rank
            && self.input_right.len() == self.residual_rank * input_dim
            && self.recurrent_left.len() == hidden_dim * self.residual_rank
            && self.recurrent_right.len() == self.residual_rank * hidden_dim
            && self.parameters().all(|value| value.is_finite())
    }

    fn materialize_weights(
        &self,
        input_dim: usize,
        hidden_dim: usize,
    ) -> MaterializedTanhRnnProjection {
        let input_weights = (0..hidden_dim * input_dim)
            .map(|index| self.input_weight(index / input_dim, index % input_dim, input_dim))
            .collect();
        let recurrent_weights = (0..hidden_dim * hidden_dim)
            .map(|index| self.recurrent_weight(index / hidden_dim, index % hidden_dim, hidden_dim))
            .collect();
        MaterializedTanhRnnProjection {
            input_weights,
            recurrent_weights,
        }
    }

    fn input_weight(&self, row: usize, column: usize, input_dim: usize) -> f32 {
        let base = seeded_tanh_input_base_weight(self.seed, row * input_dim + column);
        let residual = (0..self.residual_rank)
            .map(|rank| {
                self.input_left[row * self.residual_rank + rank]
                    * self.input_right[rank * input_dim + column]
            })
            .sum::<f32>();
        base + residual
    }

    fn recurrent_weight(&self, row: usize, column: usize, hidden_dim: usize) -> f32 {
        let base = seeded_tanh_recurrent_base_weight(self.seed, row * hidden_dim + column);
        let residual = (0..self.residual_rank)
            .map(|rank| {
                self.recurrent_left[row * self.residual_rank + rank]
                    * self.recurrent_right[rank * hidden_dim + column]
            })
            .sum::<f32>();
        base + residual
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DifferentiableRecurrentMixer {
    pub mixer_kind: RunnableMixerKind,
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub embeddings: Vec<f32>,
    pub input_weights: Vec<f32>,
    pub recurrent_weights: Vec<f32>,
    /// Present only for tanh-RNN layers using seed-generated base projections.
    pub seeded_tanh_projection: Option<SeededTanhRnnProjection>,
    pub hidden_bias: Vec<f32>,
    pub liv: Option<LivConvolutionMixer>,
    pub gated_delta: Option<GatedDeltaMixer>,
    pub state_matrix: Option<StateMatrixMixer>,
    pub ttt_hidden_state: Option<TttHiddenStateMixer>,
    /// ROSA positioned as the first shared recurrence block, distinct from legacy adapter saves.
    pub rosa: Option<RosaInspiredAdapter>,
    /// Active causal JEPA-inspired latent predictor at the first recurrence position, if selected.
    pub jepa: Option<StatePredictor>,
    /// EMA target copy of `jepa` for the auxiliary latent-prediction loss.
    /// Stop-gradient: never visited as a trainable parameter.
    pub jepa_ema: Option<StatePredictor>,
    /// Titans neural long-term memory at the first recurrence position, if selected.
    pub titans: Option<TitansMemory>,
    /// RMA slot memory at the first recurrence position, if selected.
    pub rma: Option<RmaMixer>,
    /// Additional blocks after the legacy first-mixer fields, in execution order.
    pub additional_layers: Vec<RecurrentMixerLayer>,
    pub adapter: Option<SeededLowRankAdapter>,
    pub moslora_adapter: Option<MosLoraAdapter>,
    pub rosa_adapter: Option<RosaInspiredAdapter>,
    pub sulora_adapter: Option<SuLoraAdapter>,
    /// SuLoRA boundary in the ordered recurrence stack; `None` is legacy post-stack behavior.
    pub sulora_stack_position: Option<usize>,
    /// Execution order for enabled adapters; SuLoRA may be inserted at `sulora_stack_position`.
    pub adapter_order: Vec<PostStackAdapterKind>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecurrentMixerLayer {
    pub mixer_kind: RunnableMixerKind,
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub input_weights: Vec<f32>,
    pub recurrent_weights: Vec<f32>,
    /// Present only for tanh-RNN layers using seed-generated base projections.
    pub seeded_tanh_projection: Option<SeededTanhRnnProjection>,
    pub hidden_bias: Vec<f32>,
    pub liv: Option<LivConvolutionMixer>,
    pub gated_delta: Option<GatedDeltaMixer>,
    pub state_matrix: Option<StateMatrixMixer>,
    pub ttt_hidden_state: Option<TttHiddenStateMixer>,
    /// ROSA at this ordered recurrence position, distinct from legacy post-stack adapters.
    pub rosa: Option<RosaInspiredAdapter>,
    /// Active causal JEPA-inspired latent predictor at this ordered recurrence position.
    pub jepa: Option<StatePredictor>,
    /// EMA target copy of `jepa` (stop-gradient, not trainable).
    pub jepa_ema: Option<StatePredictor>,
    /// Titans neural long-term memory at this ordered recurrence position.
    pub titans: Option<TitansMemory>,
    /// RMA slot memory at this ordered recurrence position.
    pub rma: Option<RmaMixer>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LivConvolutionMixer {
    pub input_projection: Vec<f32>,
    /// Per-channel depthwise causal kernel width (default 3, bounded to 1–8).
    pub convolution_width: usize,
    pub convolution_weights: Vec<f32>,
    pub output_projection: Vec<f32>,
}

impl LivConvolutionMixer {
    pub fn parameter_count(&self) -> usize {
        self.input_projection.len() + self.convolution_weights.len() + self.output_projection.len()
    }
}

impl RecurrentMixerLayer {
    pub fn parameter_count(&self) -> usize {
        self.input_weights.len()
            + self.recurrent_weights.len()
            + self
                .seeded_tanh_projection
                .as_ref()
                .map_or(0, SeededTanhRnnProjection::parameter_count)
            + self.hidden_bias.len()
            + self
                .liv
                .as_ref()
                .map_or(0, LivConvolutionMixer::parameter_count)
            + self
                .gated_delta
                .as_ref()
                .map_or(0, GatedDeltaMixer::parameter_count)
            + self
                .state_matrix
                .as_ref()
                .map_or(0, StateMatrixMixer::parameter_count)
            + self
                .ttt_hidden_state
                .as_ref()
                .map_or(0, TttHiddenStateMixer::parameter_count)
            + self
                .rosa
                .as_ref()
                .map_or(0, RosaInspiredAdapter::parameter_count)
            + self.jepa.as_ref().map_or(0, StatePredictor::params)
            + self
                .titans
                .as_ref()
                .map_or(0, TitansMemory::parameter_count)
            + self.rma.as_ref().map_or(0, RmaMixer::parameter_count)
    }
}

impl SeededContextModel {
    /// Describes the seed-reconstructed procedural tensors in this model.
    ///
    /// Includes the readout/projection ternary tensors and, when present, the
    /// compact tanh-RNN seed-generated base matrices (residual factors remain learned).
    pub fn procedural_manifest(&self) -> crate::procedural::ProceduralReconstructionManifest {
        let hidden_dim = self.recurrent.as_ref().map_or(0, |mixer| mixer.hidden_dim);
        let mut manifest = crate::procedural::ProceduralReconstructionManifest::for_readout_model(
            self.seed,
            self.context_buckets,
            self.vocabulary.len(),
            self.rank,
            hidden_dim,
        );
        if let Some(mixer) = &self.recurrent {
            if let Some(projection) = &mixer.seeded_tanh_projection {
                manifest.push_seeded_tanh_rnn_base(
                    "recurrent.main",
                    projection.seed,
                    mixer.embedding_dim,
                    mixer.hidden_dim,
                );
            }
            for (index, layer) in mixer.additional_layers.iter().enumerate() {
                if let Some(projection) = &layer.seeded_tanh_projection {
                    manifest.push_seeded_tanh_rnn_base(
                        &format!("recurrent.layer_{index}"),
                        projection.seed,
                        layer.input_dim,
                        layer.hidden_dim,
                    );
                }
            }
        }
        manifest
    }

    /// Combined procedural-seed manifest and learned/storage payload profile.
    pub fn procedural_storage_report(&self) -> ProceduralStorageReport {
        ProceduralStorageReport::from_model(self)
    }

    /// Reconstruction plan for the readout basis tensor (row = context bucket).
    /// Useful for budgeted/row-blocked readout evaluation.
    pub fn procedural_readout_plan(&self, row_block: usize) -> ReconstructionPlan {
        let recipe = ReadoutTensorRecipe::new(
            self.seed,
            self.context_buckets,
            self.vocabulary.len(),
            self.rank,
        );
        ReconstructionPlan::for_readout_row_block(recipe, row_block.max(1))
    }

    /// Per-entry row-block budget plan for all procedural tensors described by the manifest.
    pub fn procedural_budget_plan(
        &self,
        budget_bytes: usize,
    ) -> crate::procedural::ManifestBudgetPlan {
        self.procedural_manifest().plan_for_budget(budget_bytes)
    }

    /// Serializable genome snapshot (manifest + optional budget plan).
    pub fn procedural_genome_snapshot(
        &self,
        budget_bytes: Option<usize>,
    ) -> Result<crate::procedural::ProceduralGenomeSnapshot, String> {
        crate::procedural::ProceduralGenomeSnapshot::new(self.procedural_manifest(), budget_bytes)
    }

    /// JSON genome snapshot for diagnostics/export ("store seeds, not weights").
    pub fn procedural_genome_snapshot_json(
        &self,
        budget_bytes: Option<usize>,
    ) -> Result<String, String> {
        self.procedural_genome_snapshot(budget_bytes)?.to_json()
    }

    /// Opt-in compute-for-memory benchmark for row-block readout evaluation.
    pub fn benchmark_row_block_readout_evaluation(
        &self,
        row_block: usize,
        max_contexts: usize,
    ) -> Result<ReadoutRowBlockEvaluationReport, String> {
        benchmark_readout_row_block_evaluation(self, row_block, max_contexts)
    }

    /// Opt-in compute-for-memory benchmark for row-block readout generation (non-recurrent only).
    pub fn benchmark_row_block_readout_generation(
        &self,
        prompt: &str,
        max_characters: usize,
        temperature: f32,
        sampling_seed: u64,
        row_block: usize,
    ) -> Result<ReadoutRowBlockGenerationBenchmark, String> {
        benchmark_readout_row_block_generation(
            self,
            prompt,
            max_characters,
            temperature,
            sampling_seed,
            row_block,
        )
    }

    /// Opt-in compute-for-memory benchmark for hidden->basis projection row-block reconstruction.
    pub fn benchmark_projection_row_block(
        &self,
        row_block: usize,
    ) -> Result<ProjectionRowBlockBenchmark, String> {
        benchmark_projection_basis_row_block(self, row_block)
    }

    /// Opt-in compute-for-memory benchmark: recurrent readout probabilities with projection row-blocks.
    pub fn benchmark_recurrent_projection_row_block_readout(
        &self,
        row_block: usize,
        contexts: usize,
    ) -> Result<RecurrentProjectionRowBlockReadoutBenchmark, String> {
        benchmark_recurrent_projection_row_block_readout(self, row_block, contexts)
    }

    /// Opt-in compute-for-memory benchmark for recurrent projection-row-block generation.
    pub fn benchmark_recurrent_projection_row_block_generation(
        &self,
        prompt: &str,
        max_characters: usize,
        temperature: f32,
        sampling_seed: u64,
        row_block: usize,
    ) -> Result<RecurrentProjectionRowBlockGenerationBenchmark, String> {
        benchmark_recurrent_projection_row_block_generation(
            self,
            prompt,
            max_characters,
            temperature,
            sampling_seed,
            row_block,
        )
    }

    /// Plan and generate recurrently with a byte budget for the projection row block.
    pub fn generate_with_projection_memory_budget(
        &self,
        prompt: &str,
        max_characters: usize,
        temperature: f32,
        sampling_seed: u64,
        projection_budget_bytes: usize,
    ) -> Result<ProjectionBudgetedGeneration, String> {
        generate_text_with_projection_memory_budget(
            self,
            prompt,
            max_characters,
            temperature,
            sampling_seed,
            projection_budget_bytes,
        )
    }

    /// Seed-search a procedural scheme against this model's actual readout basis tensor.
    pub fn approximate_readout_basis_with_seed_search(
        &self,
        scheme: crate::procedural::WeightScheme,
        base_seed: u64,
        candidates: usize,
    ) -> Result<crate::procedural::SeedApproximationReport, String> {
        approximate_model_readout_basis_with_seed_search(self, scheme, base_seed, candidates)
    }

    /// Compare procedural generation families against this model's actual readout basis tensor.
    pub fn compare_readout_basis_approximation_schemes(
        &self,
        candidates: usize,
        base_seed: u64,
    ) -> Result<crate::procedural::SchemeApproximationComparison, String> {
        compare_model_readout_basis_approximation_schemes(self, candidates, base_seed)
    }

    /// Compare procedural generation families against this model's hidden-to-basis projection tensor.
    pub fn compare_projection_basis_approximation_schemes(
        &self,
        candidates: usize,
        base_seed: u64,
    ) -> Result<crate::procedural::SchemeApproximationComparison, String> {
        compare_model_projection_basis_approximation_schemes(self, candidates, base_seed)
    }

    /// Compare procedural generation families against any named manifest entry target tensor.
    pub fn compare_manifest_entry_approximation_schemes(
        &self,
        entry_name: &str,
        candidates: usize,
        base_seed: u64,
    ) -> Result<crate::procedural::SchemeApproximationComparison, String> {
        compare_model_manifest_entry_approximation_schemes(self, entry_name, candidates, base_seed)
    }

    /// JSON form of the model-shaped readout-basis scheme comparison (diagnostic/export).
    pub fn compare_readout_basis_approximation_schemes_json(
        &self,
        candidates: usize,
        base_seed: u64,
    ) -> Result<String, String> {
        let report = self.compare_readout_basis_approximation_schemes(candidates, base_seed)?;
        serde_json::to_string(&report)
            .map_err(|error| format!("Could not serialize scheme comparison: {error}"))
    }

    pub fn parameter_count(&self) -> usize {
        self.coefficients.len()
            + self.bias.len()
            + self.media_projectors.as_ref().map_or(0, |projectors| {
                projectors.image.len() + projectors.audio.len() + projectors.video.len()
            })
            + self.recurrent.as_ref().map_or(0, |mixer| {
                mixer.embeddings.len()
                    + mixer.input_weights.len()
                    + mixer.recurrent_weights.len()
                    + mixer
                        .seeded_tanh_projection
                        .as_ref()
                        .map_or(0, SeededTanhRnnProjection::parameter_count)
                    + mixer.hidden_bias.len()
                    + mixer
                        .liv
                        .as_ref()
                        .map_or(0, LivConvolutionMixer::parameter_count)
                    + mixer
                        .gated_delta
                        .as_ref()
                        .map_or(0, GatedDeltaMixer::parameter_count)
                    + mixer
                        .state_matrix
                        .as_ref()
                        .map_or(0, StateMatrixMixer::parameter_count)
                    + mixer
                        .ttt_hidden_state
                        .as_ref()
                        .map_or(0, TttHiddenStateMixer::parameter_count)
                    + mixer
                        .rosa
                        .as_ref()
                        .map_or(0, RosaInspiredAdapter::parameter_count)
                    + mixer.jepa.as_ref().map_or(0, StatePredictor::params)
                    + mixer
                        .titans
                        .as_ref()
                        .map_or(0, TitansMemory::parameter_count)
                    + mixer.rma.as_ref().map_or(0, RmaMixer::parameter_count)
                    + mixer
                        .additional_layers
                        .iter()
                        .map(RecurrentMixerLayer::parameter_count)
                        .sum::<usize>()
                    + mixer
                        .adapter
                        .as_ref()
                        .map_or(0, SeededLowRankAdapter::parameter_count)
                    + mixer
                        .moslora_adapter
                        .as_ref()
                        .map_or(0, MosLoraAdapter::parameter_count)
                    + mixer
                        .rosa_adapter
                        .as_ref()
                        .map_or(0, RosaInspiredAdapter::parameter_count)
                    + mixer
                        .sulora_adapter
                        .as_ref()
                        .map_or(0, SuLoraAdapter::trainable_parameter_count)
            })
    }

    /// Describe the actual parameter split in this prototype. The output basis is reconstructed
    /// from coordinates and the seed; optional compact tanh-RNN bases are also seed-generated.
    pub fn seed_weight_storage_profile(&self) -> SeedWeightStorageProfile {
        let generated_output_trits = self
            .context_buckets
            .saturating_mul(self.vocabulary.len())
            .saturating_mul(self.rank);
        let generated_hidden_projection_trits = self
            .recurrent
            .as_ref()
            .map_or(0, |mixer| mixer.hidden_dim.saturating_mul(self.rank));
        let generated_readout_trits =
            generated_output_trits.saturating_add(generated_hidden_projection_trits);
        let learned_readout_scalars = self.coefficients.len().saturating_add(self.bias.len());
        let learned_total_scalars = self.parameter_count();
        let f32_bytes = std::mem::size_of::<f32>();
        let mut generated_tanh_rnn_projection_weights = 0usize;
        let mut tanh_rnn_projection_seed_count = 0usize;
        let mut tanh_rnn_projection_residual_scalars = 0usize;
        if let Some(mixer) = &self.recurrent {
            let mut account =
                |input_dim: usize,
                 hidden_dim: usize,
                 projection: Option<&SeededTanhRnnProjection>| {
                    if let Some(projection) = projection {
                        generated_tanh_rnn_projection_weights =
                            generated_tanh_rnn_projection_weights
                                .saturating_add(hidden_dim.saturating_mul(input_dim))
                                .saturating_add(hidden_dim.saturating_mul(hidden_dim));
                        tanh_rnn_projection_seed_count =
                            tanh_rnn_projection_seed_count.saturating_add(1);
                        tanh_rnn_projection_residual_scalars = tanh_rnn_projection_residual_scalars
                            .saturating_add(projection.parameter_count());
                    }
                };
            account(
                mixer.embedding_dim,
                mixer.hidden_dim,
                mixer.seeded_tanh_projection.as_ref(),
            );
            for layer in &mixer.additional_layers {
                account(
                    layer.input_dim,
                    layer.hidden_dim,
                    layer.seeded_tanh_projection.as_ref(),
                );
            }
        }
        let tanh_rnn_projection_seed_bytes =
            tanh_rnn_projection_seed_count.saturating_mul(std::mem::size_of::<u64>());
        let tanh_rnn_projection_residual_f32_bytes =
            tanh_rnn_projection_residual_scalars.saturating_mul(f32_bytes);

        SeedWeightStorageProfile {
            seed_payload_bytes: std::mem::size_of_val(&self.seed),
            generated_readout_trits,
            readout_packed_ternary_equivalent_bytes: generated_readout_trits.div_ceil(5),
            readout_dense_f32_equivalent_bytes: generated_readout_trits.saturating_mul(f32_bytes),
            generated_tanh_rnn_projection_weights,
            tanh_rnn_projection_dense_f32_equivalent_bytes: generated_tanh_rnn_projection_weights
                .saturating_mul(f32_bytes),
            tanh_rnn_projection_seed_bytes,
            tanh_rnn_projection_residual_f32_bytes,
            tanh_rnn_projection_compact_payload_bytes: tanh_rnn_projection_seed_bytes
                .saturating_add(tanh_rnn_projection_residual_f32_bytes),
            learned_readout_f32_bytes: learned_readout_scalars.saturating_mul(f32_bytes),
            learned_other_f32_bytes: learned_total_scalars
                .saturating_sub(learned_readout_scalars)
                .saturating_mul(f32_bytes),
            learned_total_f32_bytes: learned_total_scalars.saturating_mul(f32_bytes),
        }
    }

    pub fn architecture_label(&self) -> String {
        let input_representation = if self.tokenizer.is_some() {
            "BPE token"
        } else {
            "character"
        };
        let base = match self.recurrent.as_ref() {
            Some(mixer) if !mixer.additional_layers.is_empty() => {
                format!("{input_representation} embedding + ordered composed recurrent layers + seed-generated ternary readout")
            }
            Some(mixer) => {
                let recurrent = match mixer.mixer_kind {
                    RunnableMixerKind::TanhRnn => "vanilla tanh recurrent mixer",
                    RunnableMixerKind::LivConvolution => {
                        "LFM2/LIV-inspired causal depthwise convolution mixer"
                    }
                    RunnableMixerKind::GatedDeltaNet => {
                        "trainable projected Gated DeltaNet recurrence"
                    }
                    RunnableMixerKind::StateMatrix => {
                        "project-defined Chimera State Matrix recurrence"
                    }
                    RunnableMixerKind::TttE2eHiddenState => {
                        "seed-initialized TTT-E2E Hidden State fast recurrence"
                    }
                    RunnableMixerKind::Rosa => "bounded ordered ROSA-inspired recurrence",
                    RunnableMixerKind::JepaPredictor => "JEPA-inspired causal latent predictor",
                    RunnableMixerKind::Titans => "Titans neural long-term memory layer",
                    RunnableMixerKind::Rma => "RMA recurrent memory array slot memory",
                };
                format!("{input_representation} embedding + {recurrent} + seed-generated ternary readout")
            }
            None => "hashed-context character model + seed-generated ternary readout".to_string(),
        };
        let inline_sulora_position = self
            .recurrent
            .as_ref()
            .and_then(|mixer| mixer.sulora_stack_position);
        let base = match inline_sulora_position {
            Some(position)
                if self
                    .recurrent
                    .as_ref()
                    .is_some_and(|mixer| mixer.additional_layers.is_empty()) =>
            {
                base.replace(
                    " + seed-generated ternary readout",
                    &format!(" + SuLoRA after recurrence block {position} + seed-generated ternary readout"),
                )
            }
            Some(position) => base.replace(
                "ordered composed recurrent layers",
                &format!("ordered composed recurrent layers with SuLoRA after block {position}"),
            ),
            None => base,
        };
        let adapter_names = self
            .recurrent
            .as_ref()
            .map(|mixer| {
                mixer
                    .adapter_order
                    .iter()
                    .filter(|kind| {
                        !(**kind == PostStackAdapterKind::SuLora
                            && mixer.sulora_stack_position.is_some())
                    })
                    .map(|kind| match kind {
                        PostStackAdapterKind::SeededLegacy => {
                            "seeded multi-branch low-rank adapter"
                        }
                        PostStackAdapterKind::Rosa => {
                            "bounded ROSA-inspired 1-bit suffix-automaton residual adapter"
                        }
                        PostStackAdapterKind::MosLora => "trainable MoSLoRA A-W-B residual adapter",
                        PostStackAdapterKind::SuLora => {
                            "bounded SuLoRA-style routed output-subspace adapter"
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" → ")
            })
            .unwrap_or_default();
        let base = if adapter_names.is_empty() {
            base
        } else {
            base.replace(
                " + seed-generated ternary readout",
                &format!(" + {adapter_names} + seed-generated ternary readout"),
            )
        };
        if self.ttt_e2e {
            format!(
                "{base} + bounded full-parameter procedural TTT-E2E-inspired adaptation (exact second-order propagation through inner updates; ROSA route locally constant; not canonical TTT-E2E)"
            )
        } else {
            base.to_string()
        }
    }
}

fn materialize_tanh_rnn_projection_layer(
    input_dim: usize,
    hidden_dim: usize,
    input_weights: &mut Vec<f32>,
    recurrent_weights: &mut Vec<f32>,
    seeded_projection: &mut Option<SeededTanhRnnProjection>,
) -> bool {
    let Some(projection) = seeded_projection.take() else {
        return false;
    };
    let materialized = projection.materialize_weights(input_dim, hidden_dim);
    *input_weights = materialized.input_weights;
    *recurrent_weights = materialized.recurrent_weights;
    true
}

fn materialize_tanh_rnn_projections(model: &mut SeededContextModel) -> usize {
    let Some(mixer) = &mut model.recurrent else {
        return 0;
    };
    let mut materialized = 0;
    if materialize_tanh_rnn_projection_layer(
        mixer.embedding_dim,
        mixer.hidden_dim,
        &mut mixer.input_weights,
        &mut mixer.recurrent_weights,
        &mut mixer.seeded_tanh_projection,
    ) {
        materialized += 1;
    }
    for layer in &mut mixer.additional_layers {
        if materialize_tanh_rnn_projection_layer(
            layer.input_dim,
            layer.hidden_dim,
            &mut layer.input_weights,
            &mut layer.recurrent_weights,
            &mut layer.seeded_tanh_projection,
        ) {
            materialized += 1;
        }
    }
    materialized
}

fn recurrent_base_probabilities(model: &SeededContextModel, context_ids: &[usize]) -> Vec<f32> {
    recurrent_base_probabilities_with_projection_cache(model, context_ids, None)
}

fn recurrent_base_probabilities_with_projection_cache(
    model: &SeededContextModel,
    context_ids: &[usize],
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
) -> Vec<f32> {
    let mixer = model
        .recurrent
        .as_ref()
        .expect("recurrent parameters required for inference benchmark");
    let embeddings = context_ids
        .iter()
        .map(|token| {
            let start = token * mixer.embedding_dim;
            mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
        })
        .collect::<Vec<_>>();
    let example = RecurrentExample {
        context_bucket: context_bucket(
            context_ids,
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        ),
        context_ids: context_ids.to_vec(),
        target: 0,
    };
    let mut probabilities = recurrent_forward_with_projection_cache(
        model,
        &example,
        &embeddings,
        None,
        projection_cache,
    )
    .logits;
    softmax_in_place(&mut probabilities);
    probabilities
}

fn recurrent_base_probabilities_with_on_demand_projection_reconstruction(
    model: &SeededContextModel,
    context_ids: &[usize],
) -> Option<(Vec<f32>, usize)> {
    recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
        model,
        context_ids,
        None,
    )
}

fn recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
    model: &SeededContextModel,
    context_ids: &[usize],
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
) -> Option<(Vec<f32>, usize)> {
    if !supports_incremental_tanh_rnn_generation(model) {
        return None;
    }
    let state = TanhRnnGenerationState::from_context(model, context_ids, projection_cache)?;
    let context_id = context_bucket(
        context_ids,
        model.context_length,
        model.context_buckets,
        model.vocabulary.len(),
    );
    Some((
        state.probabilities(model, context_id),
        state.f32_payload_bytes(),
    ))
}

fn recurrent_inference_probabilities(
    model: &SeededContextModel,
    context_ids: &[usize],
) -> Vec<f32> {
    recurrent_probabilities(model, context_ids)
}

fn recurrent_inference_probabilities_with_projection_cache(
    model: &SeededContextModel,
    context_ids: &[usize],
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
) -> Vec<f32> {
    if model.ttt_e2e {
        return recurrent_probabilities(model, context_ids);
    }
    recurrent_base_probabilities_with_projection_cache(model, context_ids, projection_cache)
}

fn benchmark_incremental_tanh_rnn_generation_inner(
    model: &SeededContextModel,
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
    projection_cache_build_milliseconds: f64,
    iterations: usize,
) -> Option<IncrementalTanhRnnGenerationBenchmark> {
    if !supports_incremental_tanh_rnn_generation(model) || model.context_length <= 1 {
        return None;
    }
    let prompt_tokens = (model.context_length / 2)
        .max(1)
        .min(model.context_length.saturating_sub(1));
    let generated_tokens_per_context = (model.context_length - prompt_tokens).min(16);
    if generated_tokens_per_context == 0 {
        return None;
    }

    const CONTEXTS: usize = 4;
    let vocabulary_span = model.vocabulary.len().saturating_sub(1).max(1);
    let traces = (0..CONTEXTS)
        .map(|sequence| {
            let prompt = (0..prompt_tokens)
                .map(|offset| 1 + (sequence * 13 + offset * 7) % vocabulary_span)
                .collect::<Vec<_>>();
            let generated = (0..generated_tokens_per_context)
                .map(|step| 1 + (sequence * 11 + step * 5) % vocabulary_span)
                .collect::<Vec<_>>();
            (prompt, generated)
        })
        .collect::<Vec<_>>();

    let mut maximum_probability_difference = 0.0_f32;
    let mut state_f32_bytes = 0;
    for (prompt, generated) in &traces {
        let mut context_ids = prompt.clone();
        let mut state =
            TanhRnnGenerationState::from_context(model, &context_ids, projection_cache)?;
        state_f32_bytes = state.f32_payload_bytes();
        for token in generated {
            let full_probabilities = recurrent_base_probabilities_with_projection_cache(
                model,
                &context_ids,
                projection_cache,
            );
            let incremental_probabilities = state.probabilities(
                model,
                context_bucket(
                    &context_ids,
                    model.context_length,
                    model.context_buckets,
                    model.vocabulary.len(),
                ),
            );
            for (full, incremental) in full_probabilities.iter().zip(incremental_probabilities) {
                maximum_probability_difference =
                    maximum_probability_difference.max((*full - incremental).abs());
            }
            context_ids.push(*token);
            state.advance(model, *token, projection_cache);
        }
    }

    let run_full_recompute_batch = || {
        for (prompt, generated) in &traces {
            let mut context_ids = prompt.clone();
            for token in generated {
                std::hint::black_box(recurrent_base_probabilities_with_projection_cache(
                    model,
                    &context_ids,
                    projection_cache,
                ));
                context_ids.push(*token);
            }
        }
    };
    let run_incremental_batch = || {
        for (prompt, generated) in &traces {
            let mut context_ids = prompt.clone();
            let mut state =
                TanhRnnGenerationState::from_context(model, &context_ids, projection_cache)
                    .expect("incremental benchmark uses an eligible tanh-RNN model");
            for token in generated {
                let context_id = context_bucket(
                    &context_ids,
                    model.context_length,
                    model.context_buckets,
                    model.vocabulary.len(),
                );
                std::hint::black_box(state.probabilities(model, context_id));
                context_ids.push(*token);
                state.advance(model, *token, projection_cache);
            }
        }
    };

    run_full_recompute_batch();
    run_incremental_batch();
    let mut full_recompute_seconds = 0.0;
    let mut incremental_seconds = 0.0;
    for iteration in 0..iterations {
        if iteration % 2 == 0 {
            let started = Instant::now();
            run_full_recompute_batch();
            full_recompute_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            run_incremental_batch();
            incremental_seconds += started.elapsed().as_secs_f64();
        } else {
            let started = Instant::now();
            run_incremental_batch();
            incremental_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            run_full_recompute_batch();
            full_recompute_seconds += started.elapsed().as_secs_f64();
        }
    }
    let full_recompute_seconds = full_recompute_seconds.max(f64::EPSILON);
    let incremental_seconds = incremental_seconds.max(f64::EPSILON);
    let measured_tokens = (iterations * CONTEXTS * generated_tokens_per_context) as f64;

    Some(IncrementalTanhRnnGenerationBenchmark {
        contexts: CONTEXTS,
        iterations,
        prompt_tokens,
        generated_tokens_per_context,
        projection_cache_f32_bytes: projection_cache.map_or(0, |cache| cache.f32_payload_bytes()),
        projection_cache_build_milliseconds,
        state_f32_bytes,
        full_recompute_elapsed_milliseconds: full_recompute_seconds * 1000.0,
        incremental_elapsed_milliseconds: incremental_seconds * 1000.0,
        full_recompute_tokens_per_second: measured_tokens / full_recompute_seconds,
        incremental_tokens_per_second: measured_tokens / incremental_seconds,
        maximum_probability_difference,
    })
}

/// Compare full-prefix recomputation with exact incremental state reuse on fixed synthetic token
/// traces. Only adapter-free all-tanh-RNN stacks with context length greater than one are measured;
/// the traces stop before the bounded context slides. Returns `Ok(None)` when those eligibility
/// conditions are not met. The report separates recurrent-state payload from any compact
/// projection-cache payload and build time. Timings are local engineering diagnostics, not
/// generation-quality or target-device evidence.
pub fn benchmark_incremental_tanh_rnn_generation(
    model: &SeededContextModel,
    iterations: usize,
) -> Result<Option<IncrementalTanhRnnGenerationBenchmark>, String> {
    validate_model(model)?;
    if !(1..=256).contains(&iterations) {
        return Err(
            "Incremental generation benchmark iterations must be between 1 and 256.".into(),
        );
    }
    if !supports_incremental_tanh_rnn_generation(model) || model.context_length <= 1 {
        return Ok(None);
    }
    let cache_build_started = Instant::now();
    let projection_cache = RecurrentTanhRnnInferenceCache::from_model(model);
    let projection_cache_build_milliseconds = if projection_cache.is_some() {
        cache_build_started.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    Ok(benchmark_incremental_tanh_rnn_generation_inner(
        model,
        projection_cache.as_ref(),
        projection_cache_build_milliseconds,
        iterations,
    ))
}

fn estimate_full_cache_build_break_even_contexts(
    full_cache_build_milliseconds: f64,
    budget_plan_milliseconds: f64,
    budgeted_cache_build_milliseconds: f64,
    full_cache_elapsed_milliseconds: f64,
    budgeted_elapsed_milliseconds: f64,
    measured_contexts: f64,
) -> Option<f64> {
    if !full_cache_build_milliseconds.is_finite()
        || !budget_plan_milliseconds.is_finite()
        || !budgeted_cache_build_milliseconds.is_finite()
        || !full_cache_elapsed_milliseconds.is_finite()
        || !budgeted_elapsed_milliseconds.is_finite()
        || !measured_contexts.is_finite()
        || measured_contexts <= 0.0
    {
        return None;
    }
    let budgeted_setup_milliseconds = budget_plan_milliseconds + budgeted_cache_build_milliseconds;
    let extra_full_cache_build_milliseconds =
        full_cache_build_milliseconds - budgeted_setup_milliseconds;
    let budgeted_extra_milliseconds_per_context =
        (budgeted_elapsed_milliseconds - full_cache_elapsed_milliseconds) / measured_contexts;
    if extra_full_cache_build_milliseconds <= 0.0 || budgeted_extra_milliseconds_per_context <= 0.0
    {
        return None;
    }
    let break_even_contexts =
        extra_full_cache_build_milliseconds / budgeted_extra_milliseconds_per_context;
    break_even_contexts
        .is_finite()
        .then_some(break_even_contexts)
}

/// Select a projection-cache strategy without materializing any seeded matrices or running inference.
/// This lets callers inspect the whole-layer cache subset and its payload/work estimates before
/// choosing whether to generate, predict, or benchmark with the same budget. It returns `Ok(None)`
/// for dense-only or otherwise ineligible models; estimates exclude allocator, activation, reference
/// cache, and other runtime memory, so they are not a peak-RAM forecast.
pub fn estimate_tanh_rnn_projection_cache_budget(
    model: &SeededContextModel,
    projection_cache_budget_bytes: usize,
) -> Result<Option<TanhRnnProjectionCacheBudgetEstimate>, String> {
    validate_model(model)?;
    if model
        .seed_weight_storage_profile()
        .generated_tanh_rnn_projection_weights
        == 0
        || !supports_incremental_tanh_rnn_generation(model)
    {
        return Ok(None);
    }
    Ok(
        select_tanh_rnn_projection_cache_budget(model, projection_cache_budget_bytes)
            .map(|(_, estimate)| estimate),
    )
}

/// Compare one caller-selected projection-cache budget with full-cache inference on fixed contexts.
/// Only compact, adapter-free all-tanh-RNN models without TTT are eligible. Partial/on-demand runs
/// are capped at eight iterations; full-cache runs allow up to 256. Per-context timings exclude
/// setup, with whole-layer planning, selected-cache materialization, and full-reference construction
/// reported separately. Payload reports are not peak-memory estimates because the benchmark also
/// needs a full-cache reference. Returns `Ok(None)` when the
/// model is ineligible. Repeating this call with different budgets gives a local CPU trade-off sweep,
/// not evidence of target-device performance or model quality.
pub fn benchmark_tanh_rnn_projection_cache_budget(
    model: &SeededContextModel,
    projection_cache_budget_bytes: usize,
    iterations: usize,
) -> Result<Option<TanhRnnProjectionCacheBudgetBenchmark>, String> {
    validate_model(model)?;
    if !(1..=256).contains(&iterations) {
        return Err(
            "Projection-cache budget benchmark iterations must be between 1 and 256.".into(),
        );
    }
    if model
        .seed_weight_storage_profile()
        .generated_tanh_rnn_projection_weights
        == 0
        || !supports_incremental_tanh_rnn_generation(model)
    {
        return Ok(None);
    }

    const CONTEXTS: usize = 4;
    let vocabulary_span = model.vocabulary.len().saturating_sub(1).max(1);
    let contexts = (0..CONTEXTS)
        .map(|sequence| {
            (0..model.context_length)
                .map(|offset| 1 + (sequence * 13 + offset * 7) % vocabulary_span)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let budget_plan_started = Instant::now();
    let (candidates, estimate) =
        select_tanh_rnn_projection_cache_budget(model, projection_cache_budget_bytes)
            .expect("eligible compact all-tanh-RNN model admits a cache plan");
    let budget_plan_milliseconds = budget_plan_started.elapsed().as_secs_f64() * 1000.0;

    let budgeted_cache_build_started = Instant::now();
    let budgeted_projection_cache = RecurrentTanhRnnInferenceCache::from_selected_candidates(
        model,
        &candidates,
        &estimate.cached_projection_layer_indices,
    );
    debug_assert_eq!(
        budgeted_projection_cache
            .as_ref()
            .map_or(0, RecurrentTanhRnnInferenceCache::f32_payload_bytes),
        estimate.selected_projection_cache_f32_bytes
    );
    let budgeted_cache_build_milliseconds = if budgeted_projection_cache.is_some() {
        budgeted_cache_build_started.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    let measured_iterations = if estimate.strategy == TanhRnnProjectionGenerationStrategy::Cached {
        iterations
    } else {
        iterations.min(8)
    };
    let (full_cache_storage, full_cache_build_milliseconds) =
        if estimate.strategy == TanhRnnProjectionGenerationStrategy::Cached {
            (None, budgeted_cache_build_milliseconds)
        } else {
            let full_cache_build_started = Instant::now();
            let full_cache = RecurrentTanhRnnInferenceCache::from_model(model)
                .expect("eligible compact all-tanh-RNN model can build a full cache");
            (
                Some(full_cache),
                full_cache_build_started.elapsed().as_secs_f64() * 1000.0,
            )
        };
    let full_cache = match estimate.strategy {
        TanhRnnProjectionGenerationStrategy::Cached => budgeted_projection_cache.as_ref(),
        TanhRnnProjectionGenerationStrategy::PartiallyCached
        | TanhRnnProjectionGenerationStrategy::OnDemand => full_cache_storage.as_ref(),
    }
    .expect("eligible compact all-tanh-RNN model has a full-cache reference");

    Ok(Some(
        benchmark_tanh_rnn_projection_cache_budget_with_full_reference(
            model,
            projection_cache_budget_bytes,
            measured_iterations,
            &estimate,
            budgeted_projection_cache.as_ref(),
            full_cache,
            budget_plan_milliseconds,
            full_cache_build_milliseconds,
            budgeted_cache_build_milliseconds,
            &contexts,
        ),
    ))
}

#[allow(clippy::too_many_arguments)]
fn benchmark_tanh_rnn_projection_cache_budget_with_full_reference(
    model: &SeededContextModel,
    projection_cache_budget_bytes: usize,
    iterations: usize,
    estimate: &TanhRnnProjectionCacheBudgetEstimate,
    budgeted_projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
    full_cache: &RecurrentTanhRnnInferenceCache,
    budget_plan_milliseconds: f64,
    full_cache_build_milliseconds: f64,
    budgeted_cache_build_milliseconds: f64,
    contexts: &[Vec<usize>],
) -> TanhRnnProjectionCacheBudgetBenchmark {
    debug_assert_eq!(
        full_cache.f32_payload_bytes(),
        estimate.estimated_full_projection_cache_f32_bytes
    );
    let budgeted_projection_cache =
        if estimate.strategy == TanhRnnProjectionGenerationStrategy::Cached {
            Some(full_cache)
        } else {
            budgeted_projection_cache
        };
    let run_batch = |projection_cache: Option<&RecurrentTanhRnnInferenceCache>| {
        for context in contexts {
            let (probabilities, _) =
                recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
                    model,
                    context,
                    projection_cache,
                )
                .expect("eligible benchmark model supports incremental recurrent inference");
            std::hint::black_box(probabilities);
        }
    };

    let mut maximum_probability_difference = 0.0_f32;
    let mut recurrent_state_f32_bytes = 0usize;
    for context in contexts {
        let (full_probabilities, _) =
            recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
                model,
                context,
                Some(full_cache),
            )
            .expect("eligible benchmark model supports full-cache inference");
        let (budgeted_probabilities, state_f32_bytes) =
            recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
                model,
                context,
                budgeted_projection_cache,
            )
            .expect("eligible benchmark model supports budgeted inference");
        recurrent_state_f32_bytes = state_f32_bytes;
        for (full, budgeted) in full_probabilities.iter().zip(budgeted_probabilities) {
            maximum_probability_difference =
                maximum_probability_difference.max((*full - budgeted).abs());
        }
    }

    run_batch(Some(full_cache));
    run_batch(budgeted_projection_cache);
    let mut full_cache_seconds = 0.0;
    let mut budgeted_seconds = 0.0;
    for iteration in 0..iterations {
        if iteration % 2 == 0 {
            let started = Instant::now();
            run_batch(Some(full_cache));
            full_cache_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            run_batch(budgeted_projection_cache);
            budgeted_seconds += started.elapsed().as_secs_f64();
        } else {
            let started = Instant::now();
            run_batch(budgeted_projection_cache);
            budgeted_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            run_batch(Some(full_cache));
            full_cache_seconds += started.elapsed().as_secs_f64();
        }
    }
    let full_cache_seconds = full_cache_seconds.max(f64::EPSILON);
    let budgeted_seconds = budgeted_seconds.max(f64::EPSILON);
    let measured_contexts = (iterations * contexts.len()) as f64;
    let full_cache_elapsed_milliseconds = full_cache_seconds * 1000.0;
    let budgeted_elapsed_milliseconds = budgeted_seconds * 1000.0;

    TanhRnnProjectionCacheBudgetBenchmark {
        contexts: contexts.len(),
        iterations,
        strategy: estimate.strategy,
        projection_cache_budget_bytes,
        estimated_full_projection_cache_f32_bytes: estimate
            .estimated_full_projection_cache_f32_bytes,
        selected_projection_cache_f32_bytes: estimate.selected_projection_cache_f32_bytes,
        cached_projection_layers: estimate.cached_projection_layers,
        cached_projection_layer_indices: estimate.cached_projection_layer_indices.clone(),
        budget_plan_milliseconds,
        full_cache_build_milliseconds,
        budgeted_cache_build_milliseconds,
        full_cache_elapsed_milliseconds,
        budgeted_elapsed_milliseconds,
        full_cache_contexts_per_second: measured_contexts / full_cache_seconds,
        budgeted_contexts_per_second: measured_contexts / budgeted_seconds,
        full_cache_build_break_even_contexts: estimate_full_cache_build_break_even_contexts(
            full_cache_build_milliseconds,
            budget_plan_milliseconds,
            budgeted_cache_build_milliseconds,
            full_cache_elapsed_milliseconds,
            budgeted_elapsed_milliseconds,
            measured_contexts,
        ),
        recurrent_state_f32_bytes,
        maximum_probability_difference,
        estimated_projection_reconstruction_work_units_per_step: estimate
            .estimated_projection_reconstruction_work_units_per_step,
        estimated_projection_reconstruction_work_units_avoided_per_step: estimate
            .estimated_projection_reconstruction_work_units_avoided_per_step,
    }
}

/// Compare five cache budgets (0%, 25%, 50%, 75%, and 100%) against one shared full-cache
/// reference. The sweep is intentionally limited to eight passes so all points remain bounded and
/// directly comparable. It builds the reference once and reuses it across points. Each point reports
/// the chosen whole-layer cache, payload, local throughput, parity, planning time, and materialization
/// times. Returns
/// `Ok(None)` for dense-only or otherwise ineligible models.
pub fn benchmark_tanh_rnn_projection_cache_budget_sweep(
    model: &SeededContextModel,
    iterations: usize,
) -> Result<Option<TanhRnnProjectionCacheBudgetSweep>, String> {
    const BUDGET_PERCENTAGES: [usize; 5] = [0, 25, 50, 75, 100];
    const CONTEXTS: usize = 4;
    validate_model(model)?;
    if !(1..=8).contains(&iterations) {
        return Err("Projection-cache budget sweep iterations must be between 1 and 8.".into());
    }
    if model
        .seed_weight_storage_profile()
        .generated_tanh_rnn_projection_weights
        == 0
        || !supports_incremental_tanh_rnn_generation(model)
    {
        return Ok(None);
    }

    let vocabulary_span = model.vocabulary.len().saturating_sub(1).max(1);
    let contexts = (0..CONTEXTS)
        .map(|sequence| {
            (0..model.context_length)
                .map(|offset| 1 + (sequence * 13 + offset * 7) % vocabulary_span)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let full_cache_build_started = Instant::now();
    let full_cache = RecurrentTanhRnnInferenceCache::from_model(model)
        .expect("eligible compact all-tanh-RNN model can build a full cache");
    let full_cache_build_milliseconds = full_cache_build_started.elapsed().as_secs_f64() * 1000.0;
    let full_cache_bytes = model
        .seed_weight_storage_profile()
        .tanh_rnn_projection_dense_f32_equivalent_bytes;

    let mut points = Vec::with_capacity(BUDGET_PERCENTAGES.len());
    for budget_percent in BUDGET_PERCENTAGES {
        let budget_bytes = full_cache_bytes.saturating_mul(budget_percent) / 100;
        let budget_plan_started = Instant::now();
        let (candidates, estimate) = select_tanh_rnn_projection_cache_budget(model, budget_bytes)
            .expect("eligible compact all-tanh-RNN model admits a cache plan");
        let budget_plan_milliseconds = budget_plan_started.elapsed().as_secs_f64() * 1000.0;
        let budgeted_cache_build_started = Instant::now();
        let budgeted_projection_cache =
            if estimate.strategy == TanhRnnProjectionGenerationStrategy::Cached {
                None
            } else {
                RecurrentTanhRnnInferenceCache::from_selected_candidates(
                    model,
                    &candidates,
                    &estimate.cached_projection_layer_indices,
                )
            };
        let budgeted_cache_build_milliseconds = match estimate.strategy {
            TanhRnnProjectionGenerationStrategy::Cached => full_cache_build_milliseconds,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
                if budgeted_projection_cache.is_some() =>
            {
                budgeted_cache_build_started.elapsed().as_secs_f64() * 1000.0
            }
            TanhRnnProjectionGenerationStrategy::PartiallyCached
            | TanhRnnProjectionGenerationStrategy::OnDemand => 0.0,
        };
        let selected_cache_payload_bytes =
            if estimate.strategy == TanhRnnProjectionGenerationStrategy::Cached {
                full_cache.f32_payload_bytes()
            } else {
                budgeted_projection_cache
                    .as_ref()
                    .map_or(0, RecurrentTanhRnnInferenceCache::f32_payload_bytes)
            };
        debug_assert_eq!(
            selected_cache_payload_bytes,
            estimate.selected_projection_cache_f32_bytes
        );
        let benchmark = benchmark_tanh_rnn_projection_cache_budget_with_full_reference(
            model,
            budget_bytes,
            iterations,
            &estimate,
            budgeted_projection_cache.as_ref(),
            &full_cache,
            budget_plan_milliseconds,
            full_cache_build_milliseconds,
            budgeted_cache_build_milliseconds,
            &contexts,
        );
        points.push(TanhRnnProjectionCacheBudgetSweepPoint {
            budget_percent,
            benchmark,
        });
    }

    Ok(Some(TanhRnnProjectionCacheBudgetSweep {
        iterations,
        points,
    }))
}

/// Compare compact inference with a dense materialization from the same trained snapshot. Timings
/// include bounded prompt adaptation on fixed vocabulary-derived contexts and use the current CPU;
/// paired batches rotate which mode runs first. Eligible all-tanh-RNN stacks also receive an on-demand
/// seeded-weight reconstruction measurement, capped at eight passes. This expensive mode has a
/// different memory/compute profile. The modes can adapt differently, so this is not a held-out
/// quality or device benchmark.
pub fn benchmark_seeded_tanh_rnn_projection_inference(
    model: &SeededContextModel,
    iterations: usize,
) -> Result<Option<TanhRnnProjectionInferenceBenchmark>, String> {
    validate_model(model)?;
    if !(1..=256).contains(&iterations) {
        return Err("Projection inference benchmark iterations must be between 1 and 256.".into());
    }
    let compact_storage = model.seed_weight_storage_profile();
    if compact_storage.generated_tanh_rnn_projection_weights == 0 {
        return Ok(None);
    }

    let mut dense_model = model.clone();
    let materialized_layers = materialize_tanh_rnn_projections(&mut dense_model);
    if materialized_layers == 0 {
        return Ok(None);
    }
    validate_model(&dense_model)?;

    const CONTEXTS: usize = 4;
    let context_length = model.context_length;
    let vocabulary_span = model.vocabulary.len().saturating_sub(1).max(1);
    let contexts = (0..CONTEXTS)
        .map(|sequence| {
            (0..context_length)
                .map(|offset| 1 + (sequence * 13 + offset * 7) % vocabulary_span)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let cache_build_started = Instant::now();
    let compact_projection_cache = if model.ttt_e2e {
        None
    } else {
        RecurrentTanhRnnInferenceCache::from_model(model)
    };
    let compact_projection_cache_build_milliseconds = if compact_projection_cache.is_some() {
        cache_build_started.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    let compact_transient_projection_cache_f32_bytes = compact_projection_cache.as_ref().map_or(
        compact_storage.tanh_rnn_projection_dense_f32_equivalent_bytes,
        RecurrentTanhRnnInferenceCache::f32_payload_bytes,
    );

    let on_demand_reconstruction_supported = supports_incremental_tanh_rnn_generation(model);
    // Per-multiply PRNG regeneration is deliberately capped to bound the optional diagnostic cost.
    const MAX_ON_DEMAND_RECONSTRUCTION_ITERATIONS: usize = 8;
    let on_demand_iterations = if on_demand_reconstruction_supported {
        iterations.min(MAX_ON_DEMAND_RECONSTRUCTION_ITERATIONS)
    } else {
        0
    };
    let mut maximum_base_probability_difference = 0.0_f32;
    let mut maximum_on_demand_probability_difference = 0.0_f32;
    let mut on_demand_state_f32_bytes = 0;
    for context in &contexts {
        let compact_probabilities = recurrent_base_probabilities_with_projection_cache(
            model,
            context,
            compact_projection_cache.as_ref(),
        );
        let dense_probabilities = recurrent_base_probabilities(&dense_model, context);
        for (compact, dense) in compact_probabilities.iter().zip(dense_probabilities) {
            maximum_base_probability_difference =
                maximum_base_probability_difference.max((*compact - dense).abs());
        }
        if on_demand_reconstruction_supported {
            let (on_demand_probabilities, state_bytes) =
                recurrent_base_probabilities_with_on_demand_projection_reconstruction(
                    model, context,
                )
                .expect("eligible stack can regenerate projection weights on demand");
            on_demand_state_f32_bytes = state_bytes;
            for (compact, on_demand) in compact_probabilities.iter().zip(on_demand_probabilities) {
                maximum_on_demand_probability_difference =
                    maximum_on_demand_probability_difference.max((*compact - on_demand).abs());
            }
        }
    }
    for context in &contexts {
        std::hint::black_box(recurrent_inference_probabilities_with_projection_cache(
            model,
            context,
            compact_projection_cache.as_ref(),
        ));
        std::hint::black_box(recurrent_inference_probabilities(&dense_model, context));
        if on_demand_reconstruction_supported {
            let (probabilities, _) =
                recurrent_base_probabilities_with_on_demand_projection_reconstruction(
                    model, context,
                )
                .expect("eligible stack can regenerate projection weights on demand");
            std::hint::black_box(probabilities);
        }
    }

    let measure_batch =
        |candidate: &SeededContextModel,
         projection_cache: Option<&RecurrentTanhRnnInferenceCache>| {
            for context in &contexts {
                std::hint::black_box(recurrent_inference_probabilities_with_projection_cache(
                    candidate,
                    context,
                    projection_cache,
                ));
            }
        };
    let measure_on_demand_batch = || {
        for context in &contexts {
            let (probabilities, _) =
                recurrent_base_probabilities_with_on_demand_projection_reconstruction(
                    model, context,
                )
                .expect("eligible stack can regenerate projection weights on demand");
            std::hint::black_box(probabilities);
        }
    };
    let time_compact_batch = || {
        let started = Instant::now();
        measure_batch(model, compact_projection_cache.as_ref());
        started.elapsed().as_secs_f64()
    };
    let time_dense_batch = || {
        let started = Instant::now();
        measure_batch(&dense_model, None);
        started.elapsed().as_secs_f64()
    };
    let time_on_demand_batch = || {
        let started = Instant::now();
        measure_on_demand_batch();
        started.elapsed().as_secs_f64()
    };
    let mut compact_seconds = 0.0;
    let mut dense_seconds = 0.0;
    let mut on_demand_seconds = 0.0;
    for iteration in 0..iterations {
        if on_demand_reconstruction_supported && iteration < on_demand_iterations {
            match iteration % 3 {
                0 => {
                    compact_seconds += time_compact_batch();
                    dense_seconds += time_dense_batch();
                    on_demand_seconds += time_on_demand_batch();
                }
                1 => {
                    dense_seconds += time_dense_batch();
                    on_demand_seconds += time_on_demand_batch();
                    compact_seconds += time_compact_batch();
                }
                _ => {
                    on_demand_seconds += time_on_demand_batch();
                    compact_seconds += time_compact_batch();
                    dense_seconds += time_dense_batch();
                }
            }
        } else if iteration % 2 == 0 {
            compact_seconds += time_compact_batch();
            dense_seconds += time_dense_batch();
        } else {
            dense_seconds += time_dense_batch();
            compact_seconds += time_compact_batch();
        }
    }
    let compact_seconds = compact_seconds.max(f64::EPSILON);
    let dense_seconds = dense_seconds.max(f64::EPSILON);
    let on_demand_seconds = on_demand_seconds.max(f64::EPSILON);
    let measured_contexts = (iterations * contexts.len()) as f64;
    let incremental_generation = benchmark_incremental_tanh_rnn_generation_inner(
        model,
        compact_projection_cache.as_ref(),
        compact_projection_cache_build_milliseconds,
        iterations,
    );
    let on_demand_projection_reconstruction =
        on_demand_reconstruction_supported.then_some(TanhRnnProjectionRegenerationBenchmark {
            contexts: contexts.len(),
            iterations: on_demand_iterations,
            elapsed_milliseconds: on_demand_seconds * 1000.0,
            contexts_per_second: (on_demand_iterations * contexts.len()) as f64 / on_demand_seconds,
            transient_projection_cache_f32_bytes: 0,
            recurrent_state_f32_bytes: on_demand_state_f32_bytes,
            maximum_probability_difference: maximum_on_demand_probability_difference,
        });

    Ok(Some(TanhRnnProjectionInferenceBenchmark {
        contexts: contexts.len(),
        iterations,
        compact_transient_projection_cache_f32_bytes,
        compact_projection_cache_reused_across_contexts: compact_projection_cache.is_some(),
        compact_projection_cache_build_milliseconds,
        compact_elapsed_milliseconds: compact_seconds * 1000.0,
        dense_elapsed_milliseconds: dense_seconds * 1000.0,
        compact_contexts_per_second: measured_contexts / compact_seconds,
        dense_contexts_per_second: measured_contexts / dense_seconds,
        maximum_base_probability_difference,
        incremental_generation,
        on_demand_projection_reconstruction,
    }))
}

#[derive(Debug, Clone)]
pub struct TrainingReport {
    pub model: SeededContextModel,
    pub continued_from_existing_model: bool,
    pub epochs_completed: usize,
    pub cancelled: bool,
    pub training_examples: usize,
    pub validation_examples: usize,
    pub source_bytes_read: usize,
    pub source_files_read: usize,
    pub source_truncated: bool,
    pub initial_train_loss: f32,
    pub final_train_loss: f32,
    pub initial_validation_loss: f32,
    pub final_validation_loss: f32,
    pub final_validation_accuracy_percent: f32,
    pub history: Vec<TrainingProgress>,
}

/// Bounded, from-scratch BPE/recurrent training settings. The BPE path preserves case and
/// punctuation, uses chronological 70/15/15 splits, and caps context at 128 tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenTrainingConfig {
    pub epochs: usize,
    pub seed: u64,
    pub learning_rate: f32,
    pub context_length: usize,
    pub vocabulary_size: usize,
    pub min_pair_frequency: usize,
}

impl Default for TokenTrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 8,
            seed: 0x5eed_c0de,
            learning_rate: 0.05,
            context_length: 32,
            vocabulary_size: MAX_TOKEN_VOCABULARY_SIZE,
            min_pair_frequency: 2,
        }
    }
}

fn validate_token_training_config(config: TokenTrainingConfig) -> Result<(), String> {
    if !(1..=40).contains(&config.epochs) {
        return Err("Token training epochs must be between 1 and 40.".into());
    }
    if !config.learning_rate.is_finite() || !(0.001..=0.5).contains(&config.learning_rate) {
        return Err(
            "Token training learning rate must be finite and between 0.001 and 0.5.".into(),
        );
    }
    if !(1..=MAX_TOKEN_CONTEXT_LENGTH).contains(&config.context_length) {
        return Err(format!(
            "BPE context length must be between 1 and {MAX_TOKEN_CONTEXT_LENGTH} tokens."
        ));
    }
    if !(2..=MAX_TOKEN_VOCABULARY_SIZE).contains(&config.vocabulary_size) {
        return Err(format!(
            "BPE model vocabulary size must be between 2 and {MAX_TOKEN_VOCABULARY_SIZE}."
        ));
    }
    if config.min_pair_frequency == 0 {
        return Err("BPE minimum pair frequency must be at least one.".into());
    }
    Ok(())
}

fn initialize_token_model(
    seed: u64,
    context_length: usize,
    tokenizer: BpeTokenizer,
    projection_mode: TanhRnnProjectionMode,
) -> SeededContextModel {
    let vocabulary_size = tokenizer.vocabulary().len();
    let architecture = RecurrentCompositionConfig::from(RecurrentArchitectureConfig::default());
    SeededContextModel {
        seed,
        rank: architecture.readout_rank,
        context_length,
        context_buckets: CONTEXT_BUCKET_COUNT,
        vocabulary: tokenizer.vocabulary().to_vec(),
        coefficients: (0..CONTEXT_BUCKET_COUNT * architecture.readout_rank)
            .map(|index| ((mix64(seed ^ index as u64) % 2001) as f32 / 100_000.0) - 0.01)
            .collect(),
        bias: vec![0.0; vocabulary_size],
        ttt_e2e: false,
        recurrent: Some(
            initialize_recurrent_mixer_with_composition_and_projection_mode(
                seed,
                vocabulary_size,
                &architecture,
                projection_mode,
            ),
        ),
        media_projectors: None,
        tokenizer: Some(tokenizer),
    }
}

#[derive(Debug, Clone)]
pub struct TokenTrainingReport {
    pub model: SeededContextModel,
    pub continued_from_existing_model: bool,
    pub epochs_completed: usize,
    pub cancelled: bool,
    pub training_tokens: usize,
    pub validation_tokens: usize,
    pub test_tokens: usize,
    pub training_examples: usize,
    pub validation_examples: usize,
    pub test_examples: usize,
    pub tokenizer_training_characters: usize,
    pub source_bytes_read: usize,
    pub source_files_read: usize,
    pub source_truncated: bool,
    pub initial_train_loss: f32,
    pub final_train_loss: f32,
    pub initial_validation_loss: f32,
    pub final_validation_loss: f32,
    pub final_validation_accuracy_percent: f32,
    pub final_test_loss: f32,
    pub final_test_accuracy_percent: f32,
    pub history: Vec<TrainingProgress>,
}

/// Metrics for bounded prompt/response JSONL training. Loss is applied only to assistant
/// response tokens; prompt and non-assistant message tokens are context, not targets.
#[derive(Debug, Clone)]
pub struct SupervisedTokenTrainingReport {
    pub model: SeededContextModel,
    pub continued_from_existing_model: bool,
    pub epochs_completed: usize,
    pub cancelled: bool,
    pub training_conversations: usize,
    pub validation_conversations: usize,
    pub test_conversations: usize,
    pub training_assistant_turns: usize,
    pub validation_assistant_turns: usize,
    pub test_assistant_turns: usize,
    pub training_response_tokens: usize,
    pub validation_response_tokens: usize,
    pub test_response_tokens: usize,
    pub training_examples: usize,
    pub validation_examples: usize,
    pub test_examples: usize,
    pub tokenizer_training_characters: usize,
    pub source_bytes_read: usize,
    pub initial_train_loss: f32,
    pub final_train_loss: f32,
    pub initial_validation_loss: f32,
    pub final_validation_loss: f32,
    pub final_validation_accuracy_percent: f32,
    pub final_test_loss: f32,
    pub final_test_accuracy_percent: f32,
    pub history: Vec<TrainingProgress>,
}

/// One deterministic free-generation sample from the final chronological test partition.
/// Whitespace-token F1 is a lexical overlap proxy, not a semantic or capability score.
#[derive(Debug, Clone, PartialEq)]
pub struct SupervisedTokenGenerationEvaluationCase {
    /// One-based non-empty record index in the supplied JSONL dataset.
    pub conversation_index: usize,
    /// One-based assistant-turn index within the conversation.
    pub assistant_turn_index: usize,
    pub prompt: String,
    pub reference_response: String,
    pub generated_response: String,
    /// Exact response equality after trimming leading and trailing whitespace.
    pub trimmed_exact_match: bool,
    /// Multiset overlap F1 over case-sensitive whitespace-separated tokens.
    pub whitespace_token_f1_percent: f32,
}

/// Bounded free-generation inspection on the file's chronological 15% test tail.
/// The caller must ensure this tail is genuinely unseen in the model's entire training history.
#[derive(Debug, Clone, PartialEq)]
pub struct SupervisedTokenGenerationEvaluationReport {
    pub source_label: String,
    pub model_seed: u64,
    pub input_conversations: usize,
    pub test_conversations: usize,
    pub available_test_assistant_turns: usize,
    pub evaluated_assistant_turns: usize,
    pub sampled_test_turns: bool,
    pub trimmed_exact_matches: usize,
    pub trimmed_exact_match_percent: f32,
    pub mean_whitespace_token_f1_percent: f32,
    pub max_new_characters: usize,
    pub temperature: f32,
    pub sampling_seed: u64,
    pub source_bytes_read: usize,
    pub cases: Vec<SupervisedTokenGenerationEvaluationCase>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptResponsePair {
    prompt: String,
    response: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SupervisedConversation {
    assistant_turns: Vec<PromptResponsePair>,
    tokenizer_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusSource {
    pub bytes: Vec<u8>,
    pub files_read: usize,
    pub directories_scanned: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeedCandidateEvaluation {
    pub seed: u64,
    pub validation_loss: f32,
    pub validation_accuracy_percent: f32,
    pub epochs_completed: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AutoLearnQualityReport {
    pub baseline_seed: u64,
    pub candidate_seed: u64,
    pub examples: usize,
    pub baseline_loss: f32,
    pub candidate_loss: f32,
    pub baseline_accuracy_percent: f32,
    pub candidate_accuracy_percent: f32,
    pub accepted: bool,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeedOptimizerTestCandidate {
    pub seed: u64,
    pub loss: f32,
    pub accuracy_percent: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeedOptimizerIndependentTestReport {
    pub examples: usize,
    pub baseline: SeedOptimizerTestCandidate,
    pub spsa_best: SeedOptimizerTestCandidate,
    pub evolutionary_best: SeedOptimizerTestCandidate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeedOptimizerMethodReport {
    pub best: SeedCandidateEvaluation,
    pub best_model: SeededContextModel,
    pub candidates: Vec<SeedCandidateEvaluation>,
    pub steps_completed: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeedOptimizerComparisonReport {
    pub baseline: SeedCandidateEvaluation,
    pub baseline_model: SeededContextModel,
    pub spsa: SeedOptimizerMethodReport,
    pub evolutionary: SeedOptimizerMethodReport,
    pub candidates_per_optimizer: usize,
    pub epochs_per_candidate: usize,
    pub total_candidate_fits: usize,
    pub cancelled: bool,
    pub independent_test: SeedOptimizerIndependentTestReport,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeedEvolutionReport {
    pub warmup_baseline: SeedCandidateEvaluation,
    pub warmup_model: SeededContextModel,
    pub evolutionary: SeedOptimizerMethodReport,
    pub candidates_requested: usize,
    pub epochs_per_candidate: usize,
    pub total_candidate_fits: usize,
    pub cancelled: bool,
    pub independent_test_examples: usize,
    pub warmup_test: SeedOptimizerTestCandidate,
    pub evolved_test: SeedOptimizerTestCandidate,
}

#[derive(Debug, Clone, Copy)]
pub struct TwoPhaseTrainingConfig {
    pub seed: u64,
    pub warmup_epochs: usize,
    pub context_length: usize,
    pub learning_rate: f32,
    pub evolve_seed: bool,
    pub evolution_candidates: usize,
    pub epochs_per_evolution_candidate: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentArchitectureConfig {
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub readout_rank: usize,
    pub mixer_kind: RunnableMixerKind,
    pub adapter: Option<SeededAdapterConfig>,
    pub moslora_adapter: Option<MosLoraConfig>,
    pub sulora_adapter: Option<SuLoraConfig>,
    pub rosa_adapter: bool,
    pub rosa_input_gradient_tau_micros: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurrentCompositionConfig {
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub readout_rank: usize,
    pub mixer_kinds: Vec<RunnableMixerKind>,
    /// Empty means source-proportional defaults for backward-compatible callers.
    /// LIV kernel widths aligned with each mixer; empty means the documented default width 3.
    pub liv_convolution_widths: Vec<Option<usize>>,
    pub ttt_hidden_state_configs: Vec<Option<TttHiddenStateConfig>>,
    /// Titans settings aligned with each mixer; empty means MAL defaults.
    pub titans_configs: Vec<Option<TitansLayerConfig>>,
    /// RMA settings aligned with each mixer; empty means default slot count.
    pub rma_configs: Vec<Option<RmaLayerConfig>>,
    pub adapter: Option<SeededAdapterConfig>,
    pub moslora_adapter: Option<MosLoraConfig>,
    pub sulora_adapter: Option<SuLoraConfig>,
    pub sulora_stack_position: Option<usize>,
    pub rosa_adapter: bool,
    pub rosa_input_gradient_tau_micros: u32,
    /// Explicit order for enabled adapter kinds. Each enabled kind appears once.
    pub adapter_order: Vec<PostStackAdapterKind>,
}

impl From<&RunnableArchitecture> for RecurrentCompositionConfig {
    fn from(architecture: &RunnableArchitecture) -> Self {
        Self {
            embedding_dim: architecture.embedding_dim,
            hidden_dim: architecture.hidden_dim,
            readout_rank: architecture.readout_rank,
            mixer_kinds: architecture.mixer_kinds.clone(),
            liv_convolution_widths: architecture.liv_convolution_widths.clone(),
            ttt_hidden_state_configs: architecture.ttt_hidden_state_configs.clone(),
            titans_configs: architecture.titans_configs.clone(),
            rma_configs: architecture.rma_configs.clone(),
            adapter: architecture.adapter,
            moslora_adapter: architecture.moslora_adapter,
            sulora_adapter: architecture.sulora_adapter,
            sulora_stack_position: architecture.sulora_stack_position,
            rosa_adapter: architecture.rosa_adapter,
            rosa_input_gradient_tau_micros: architecture.rosa_input_gradient_tau_micros,
            adapter_order: architecture.adapter_order.clone(),
        }
    }
}

impl Default for RecurrentArchitectureConfig {
    fn default() -> Self {
        Self {
            embedding_dim: MAX_RUNNABLE_EMBEDDING_DIM,
            hidden_dim: MAX_RUNNABLE_HIDDEN_DIM,
            readout_rank: BASIS_RANK,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        }
    }
}

impl From<RecurrentArchitectureConfig> for RecurrentCompositionConfig {
    fn from(config: RecurrentArchitectureConfig) -> Self {
        Self {
            embedding_dim: config.embedding_dim,
            hidden_dim: config.hidden_dim,
            readout_rank: config.readout_rank,
            mixer_kinds: vec![config.mixer_kind],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: config.adapter,
            moslora_adapter: config.moslora_adapter,
            sulora_adapter: config.sulora_adapter,
            sulora_stack_position: None,
            rosa_adapter: config.rosa_adapter,
            rosa_input_gradient_tau_micros: config.rosa_input_gradient_tau_micros,
            adapter_order: [
                config.adapter.map(|_| PostStackAdapterKind::SeededLegacy),
                config.rosa_adapter.then_some(PostStackAdapterKind::Rosa),
                config
                    .moslora_adapter
                    .map(|_| PostStackAdapterKind::MosLora),
                config.sulora_adapter.map(|_| PostStackAdapterKind::SuLora),
            ]
            .into_iter()
            .flatten()
            .collect(),
        }
    }
}

impl RecurrentCompositionConfig {
    fn effective_liv_convolution_widths(&self) -> Vec<Option<usize>> {
        if self.liv_convolution_widths.is_empty() {
            self.mixer_kinds
                .iter()
                .map(|kind| {
                    (*kind == RunnableMixerKind::LivConvolution)
                        .then_some(DEFAULT_LIV_CONVOLUTION_WIDTH)
                })
                .collect()
        } else {
            self.liv_convolution_widths.clone()
        }
    }

    fn effective_ttt_hidden_state_configs(&self) -> Vec<Option<TttHiddenStateConfig>> {
        if self.ttt_hidden_state_configs.is_empty() {
            self.mixer_kinds
                .iter()
                .map(|kind| {
                    (*kind == RunnableMixerKind::TttE2eHiddenState)
                        .then_some(TttHiddenStateConfig::default())
                })
                .collect()
        } else {
            self.ttt_hidden_state_configs.clone()
        }
    }

    fn effective_titans_configs(&self) -> Vec<Option<TitansLayerConfig>> {
        if self.titans_configs.is_empty() {
            self.mixer_kinds
                .iter()
                .map(|kind| {
                    (*kind == RunnableMixerKind::Titans).then_some(TitansLayerConfig::default())
                })
                .collect()
        } else {
            self.titans_configs.clone()
        }
    }

    fn effective_rma_configs(&self) -> Vec<Option<RmaLayerConfig>> {
        if self.rma_configs.is_empty() {
            self.mixer_kinds
                .iter()
                .map(|kind| (*kind == RunnableMixerKind::Rma).then_some(RmaLayerConfig::default()))
                .collect()
        } else {
            self.rma_configs.clone()
        }
    }

    fn effective_adapter_order(&self) -> Vec<PostStackAdapterKind> {
        if !self.adapter_order.is_empty() {
            return self.adapter_order.clone();
        }
        [
            self.adapter.map(|_| PostStackAdapterKind::SeededLegacy),
            self.rosa_adapter.then_some(PostStackAdapterKind::Rosa),
            self.moslora_adapter.map(|_| PostStackAdapterKind::MosLora),
            self.sulora_adapter.map(|_| PostStackAdapterKind::SuLora),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_RUNNABLE_EMBEDDING_DIM).contains(&self.embedding_dim)
            || !(1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&self.hidden_dim)
            || !(1..=MAX_RUNNABLE_READOUT_RANK).contains(&self.readout_rank)
            || self.mixer_kinds.is_empty()
            || self.mixer_kinds.len() > crate::architecture::MAX_RUNNABLE_RECURRENCE_LAYERS
        {
            return Err(format!(
                "Runnable compositions support embedding dimensions 1–{MAX_RUNNABLE_EMBEDDING_DIM}, hidden widths 1–{MAX_RUNNABLE_HIDDEN_DIM}, readout ranks 1–{MAX_RUNNABLE_READOUT_RANK}, and 1–{} ordered recurrence layers.",
                crate::architecture::MAX_RUNNABLE_RECURRENCE_LAYERS
            ));
        }
        if let Some(adapter) = self.adapter {
            adapter.validate_for(self.hidden_dim)?;
        }
        let liv_convolution_widths = self.effective_liv_convolution_widths();
        let ttt_hidden_state_configs = self.effective_ttt_hidden_state_configs();
        if self
            .mixer_kinds
            .iter()
            .zip(&liv_convolution_widths)
            .any(|(kind, width)| match (kind, width) {
                (RunnableMixerKind::LivConvolution, Some(width)) => {
                    !(MIN_LIV_CONVOLUTION_WIDTH..=MAX_LIV_CONVOLUTION_WIDTH).contains(width)
                }
                (RunnableMixerKind::LivConvolution, None) | (_, Some(_)) => true,
                (_, None) => false,
            })
        {
            return Err("LIV convolution widths must align with LIV blocks only and remain within their bounded kernel range.".into());
        }
        if self
            .mixer_kinds
            .iter()
            .zip(&ttt_hidden_state_configs)
            .any(|(kind, config)| match (kind, config) {
                (RunnableMixerKind::TttE2eHiddenState, Some(config)) => config.validate().is_err(),
                (RunnableMixerKind::TttE2eHiddenState, None) => true,
                (_, None) => false,
                (_, Some(_)) => true,
            })
        {
            return Err("TTT-E2E Hidden State settings must align with TTT-E2E Hidden State layers only and remain within the bounded update-rate range.".into());
        }
        let titans_configs = self.effective_titans_configs();
        if self
            .mixer_kinds
            .iter()
            .zip(&titans_configs)
            .any(|(kind, config)| match (kind, config) {
                (RunnableMixerKind::Titans, Some(_)) => false,
                (RunnableMixerKind::Titans, None) | (_, Some(_)) => true,
                (_, None) => false,
            })
        {
            return Err("Titans settings must align with Titans layers only.".into());
        }
        let rma_configs = self.effective_rma_configs();
        if self
            .mixer_kinds
            .iter()
            .zip(&rma_configs)
            .any(|(kind, config)| match (kind, config) {
                (RunnableMixerKind::Rma, Some(config)) => config.validate().is_err(),
                (RunnableMixerKind::Rma, None) | (_, Some(_)) => true,
                (_, None) => false,
            })
        {
            return Err(
                "RMA settings must align with RMA layers only and keep the slot count in range."
                    .into(),
            );
        }
        if matches!(
            self.mixer_kinds[0],
            RunnableMixerKind::Titans | RunnableMixerKind::Rma
        ) && self.embedding_dim != self.hidden_dim
        {
            return Err(
                "Titans/RMA layers consume hidden-width inputs; as the first block, the embedding and hidden widths must match."
                    .into(),
            );
        }
        let rosa_recurrence_count = self
            .mixer_kinds
            .iter()
            .filter(|kind| **kind == RunnableMixerKind::Rosa)
            .count();
        if rosa_recurrence_count > 1
            || (self.mixer_kinds[0] == RunnableMixerKind::Rosa
                && self.embedding_dim != self.hidden_dim)
        {
            return Err("The bounded ROSA recurrence supports one ordered placement; as the first block, its input and hidden widths must match.".into());
        }
        if let Some(adapter) = self.moslora_adapter {
            adapter.validate_for(self.hidden_dim)?;
        }
        if let Some(adapter) = self.sulora_adapter {
            adapter.validate_for(self.hidden_dim)?;
        }
        if self.sulora_stack_position.is_some_and(|position| {
            self.sulora_adapter.is_none() || !(1..=self.mixer_kinds.len()).contains(&position)
        }) {
            return Err("In-stack SuLoRA must follow at least one configured recurrence block and cannot follow beyond the final block.".into());
        }
        let has_rosa = self.rosa_adapter || rosa_recurrence_count > 0;
        if has_rosa && self.hidden_dim > crate::rosa::MAX_ROSA_CHANNELS {
            return Err(format!(
                "The bounded ROSA-inspired adapter supports hidden widths up to {}.",
                crate::rosa::MAX_ROSA_CHANNELS
            ));
        }
        if has_rosa
            && !(crate::rosa::MIN_ROSA_INPUT_GRADIENT_TAU_MICROS
                ..=crate::rosa::MAX_ROSA_INPUT_GRADIENT_TAU_MICROS)
                .contains(&self.rosa_input_gradient_tau_micros)
        {
            return Err(
                "The bounded ROSA input-gradient tau must be between 0.0001 and 0.01.".into(),
            );
        }
        let expected_count = usize::from(self.adapter.is_some())
            + usize::from(self.rosa_adapter)
            + usize::from(self.moslora_adapter.is_some());
        let expected_count = expected_count + usize::from(self.sulora_adapter.is_some());
        let order = self.effective_adapter_order();
        if order.len() != expected_count
            || order
                .iter()
                .enumerate()
                .any(|(index, kind)| order[..index].contains(kind))
            || order.iter().any(|kind| match kind {
                PostStackAdapterKind::SeededLegacy => self.adapter.is_none(),
                PostStackAdapterKind::Rosa => !self.rosa_adapter,
                PostStackAdapterKind::MosLora => self.moslora_adapter.is_none(),
                PostStackAdapterKind::SuLora => self.sulora_adapter.is_none(),
            })
        {
            return Err(
                "Post-stack adapter order must contain each enabled adapter exactly once and no disabled adapter."
                    .into(),
            );
        }
        Ok(())
    }
}

fn validate_tanh_rnn_projection_mode(
    mode: TanhRnnProjectionMode,
    architecture: &RecurrentCompositionConfig,
) -> Result<(), String> {
    match mode {
        TanhRnnProjectionMode::Dense => Ok(()),
        TanhRnnProjectionMode::SeededLowRankResidual { residual_rank } => {
            if !(1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&residual_rank) {
                return Err(format!(
                    "Seeded tanh-RNN residual rank must be between 1 and {MAX_RUNNABLE_HIDDEN_DIM}."
                ));
            }
            if !architecture
                .mixer_kinds
                .contains(&RunnableMixerKind::TanhRnn)
            {
                return Err(
                    "Seeded tanh-RNN projection mode requires at least one tanh-RNN block.".into(),
                );
            }
            Ok(())
        }
    }
}

#[derive(Debug, Clone)]
pub enum TwoPhaseProgress {
    Warmup(TrainingProgress),
    DenseProjectionControl(TrainingProgress),
    Evolution(String),
}

#[derive(Debug, Clone)]
pub struct TanhRnnProjectionDenseControlReport {
    pub epochs_completed: usize,
    pub cancelled: bool,
    pub training_examples: usize,
    pub validation_examples: usize,
    pub final_validation_loss: f32,
    pub final_validation_accuracy_percent: f32,
    pub storage: SeedWeightStorageProfile,
    pub independent_test_examples: usize,
    pub test: SeedOptimizerTestCandidate,
}

#[derive(Debug, Clone)]
pub struct TwoPhasePretrainingReport {
    pub warmup: TrainingReport,
    pub independent_test_examples: usize,
    pub warmup_test: SeedOptimizerTestCandidate,
    pub tanh_rnn_projection_benchmark: Option<TanhRnnProjectionInferenceBenchmark>,
    pub dense_tanh_rnn_projection_control: Option<TanhRnnProjectionDenseControlReport>,
    pub evolution: Option<SeedEvolutionReport>,
    pub evolution_error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeedOptimizerComparisonConfig {
    pub initial_seed: u64,
    pub candidates_per_optimizer: usize,
    pub epochs_per_candidate: usize,
    pub learning_rate: f32,
    pub context_length: usize,
}

/// Train a tiny character-level next-symbol model with a bounded hashed context.
/// Ternary basis weights are generated deterministically from `seed`; only the low-rank
/// coefficients and output bias are learned. The corpus is bounded and never modified.
#[cfg(test)]
pub fn train_corpus_file(
    path: &Path,
    epochs: usize,
    seed: u64,
    learning_rate: f32,
    context_length: usize,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    train_corpus_file_inner(
        TrainingRequest {
            path,
            corpus_snapshot: None,
            epochs,
            seed,
            learning_rate,
            context_length,
            split_plan: SplitPlan::StandardTrainValidation,
            initial_model: None,
            cancellation: None,
        },
        progress,
    )
}

/// Train a new model with cooperative cancellation checked between complete epochs.
pub fn train_corpus_file_cancellable(
    path: &Path,
    epochs: usize,
    seed: u64,
    learning_rate: f32,
    context_length: usize,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    train_corpus_file_inner(
        TrainingRequest {
            path,
            corpus_snapshot: None,
            epochs,
            seed,
            learning_rate,
            context_length,
            split_plan: SplitPlan::StandardTrainValidation,
            initial_model: None,
            cancellation: Some(cancellation),
        },
        progress,
    )
}

/// Train a new BPE/recurrent language model from the selected local corpus. The tokenizer is
/// learned from the chronological training prefix only; validation and test tokens are never used
/// to build its vocabulary or update weights.
pub fn train_tokenized_corpus_file_cancellable(
    path: &Path,
    config: TokenTrainingConfig,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<TokenTrainingReport, String> {
    train_tokenized_corpus_file_with_projection_mode_cancellable(
        path,
        config,
        TanhRnnProjectionMode::Dense,
        cancellation,
        progress,
    )
}

/// Train a new BPE model with an explicit tanh-RNN projection storage mode. Seed-regenerated
/// projections are opt-in; continuation APIs always preserve the loaded checkpoint's mode.
pub fn train_tokenized_corpus_file_with_projection_mode_cancellable(
    path: &Path,
    config: TokenTrainingConfig,
    projection_mode: TanhRnnProjectionMode,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<TokenTrainingReport, String> {
    train_tokenized_corpus_file_inner(path, config, None, projection_mode, cancellation, progress)
}

/// Continue a BPE/recurrent checkpoint without rebuilding its tokenizer or reinitializing weights.
pub fn continue_tokenized_training_from_model_cancellable(
    path: &Path,
    model: SeededContextModel,
    epochs: usize,
    learning_rate: f32,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<TokenTrainingReport, String> {
    let config = TokenTrainingConfig {
        epochs,
        seed: model.seed,
        learning_rate,
        context_length: model.context_length,
        vocabulary_size: model.vocabulary.len(),
        min_pair_frequency: 1,
    };
    train_tokenized_corpus_file_inner(
        path,
        config,
        Some(model),
        TanhRnnProjectionMode::Dense,
        cancellation,
        progress,
    )
}

/// Train a from-scratch BPE model from bounded prompt/response JSONL or role-message JSONL.
/// Only assistant response tokens contribute targets; prompt, system, and user text are context.
/// Chronological conversation-level splits keep every turn from a record in one split.
pub fn train_supervised_token_jsonl_cancellable(
    path: &Path,
    config: TokenTrainingConfig,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<SupervisedTokenTrainingReport, String> {
    train_supervised_token_jsonl_with_projection_mode_cancellable(
        path,
        config,
        TanhRnnProjectionMode::Dense,
        cancellation,
        progress,
    )
}

/// Train supervised BPE JSONL with an explicit tanh-RNN projection storage mode. The mode affects
/// only new models; continuation always retains the loaded checkpoint's existing parameterization.
pub fn train_supervised_token_jsonl_with_projection_mode_cancellable(
    path: &Path,
    config: TokenTrainingConfig,
    projection_mode: TanhRnnProjectionMode,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<SupervisedTokenTrainingReport, String> {
    train_supervised_token_jsonl_inner(path, config, None, projection_mode, cancellation, progress)
}

/// Continue a BPE checkpoint on the same bounded supervised JSONL objective, reusing its
/// tokenizer and weights. The configured token context cannot change during continuation.
pub fn continue_supervised_token_jsonl_from_model_cancellable(
    path: &Path,
    model: SeededContextModel,
    epochs: usize,
    learning_rate: f32,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<SupervisedTokenTrainingReport, String> {
    let config = TokenTrainingConfig {
        epochs,
        seed: model.seed,
        learning_rate,
        context_length: model.context_length,
        vocabulary_size: model.vocabulary.len(),
        min_pair_frequency: 1,
    };
    train_supervised_token_jsonl_inner(
        path,
        config,
        Some(model),
        TanhRnnProjectionMode::Dense,
        cancellation,
        progress,
    )
}

/// Free-generate responses for up to 32 evenly spaced assistant turns from the JSONL file's
/// chronological test tail. Compact projection matrices are cached once and reused across sampled
/// prompts (except on the TTT path), avoiding repeated reconstruction but retaining the same
/// transient projection payload during evaluation. The caller is responsible for ensuring those
/// examples were not seen in any earlier training or continuation run; provenance cannot be inferred
/// from a checkpoint.
pub fn evaluate_supervised_token_generation_on_test_tail(
    path: &Path,
    model: &SeededContextModel,
    max_new_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<SupervisedTokenGenerationEvaluationReport, String> {
    validate_model(model)?;
    if model.tokenizer.is_none() || model.recurrent.is_none() {
        return Err("Free-generation evaluation requires a recurrent BPE token checkpoint.".into());
    }
    if max_new_characters > MAX_SUPERVISED_GENERATION_EVALUATION_CHARS {
        return Err(format!(
            "Free-generation evaluation is capped at {MAX_SUPERVISED_GENERATION_EVALUATION_CHARS} characters per response."
        ));
    }
    validate_generation_arguments(max_new_characters, temperature)?;
    let (conversations, source_bytes_read) = read_supervised_jsonl(path)?;
    let (_, validation_end) = split_boundaries(conversations.len(), SplitPlan::SeedSearchThreeWay);
    let test_conversations = conversations.len().saturating_sub(validation_end);
    let mut test_turns = Vec::new();
    for (conversation_index, conversation) in conversations.iter().enumerate().skip(validation_end)
    {
        for (assistant_turn_index, pair) in conversation.assistant_turns.iter().enumerate() {
            test_turns.push((conversation_index, assistant_turn_index, pair));
        }
    }
    if test_turns.is_empty() {
        return Err("The chronological test tail contains no assistant turns to evaluate.".into());
    }

    let evaluated_assistant_turns = test_turns
        .len()
        .min(MAX_SUPERVISED_GENERATION_EVALUATION_CASES);
    // One immutable projection cache serves every sampled prompt instead of regenerating the same
    // compact matrices once per test response. TTT adaptation remains request-local and uncached.
    let projection_cache = if model.ttt_e2e {
        None
    } else {
        RecurrentTanhRnnInferenceCache::from_model(model)
    };
    let mut cases = Vec::with_capacity(evaluated_assistant_turns);
    let mut trimmed_exact_matches = 0usize;
    let mut summed_whitespace_token_f1 = 0.0_f32;
    for sample_index in 0..evaluated_assistant_turns {
        let turn_index = if test_turns.len() <= MAX_SUPERVISED_GENERATION_EVALUATION_CASES {
            sample_index
        } else {
            sample_index * (test_turns.len() - 1) / (evaluated_assistant_turns - 1)
        };
        let (conversation_index, assistant_turn_index, pair) = test_turns[turn_index];
        let case_seed = sampling_seed
            ^ mix64(((conversation_index as u64) << 32) | assistant_turn_index as u64);
        let generated_response = generate_text_internal_with_projection_cache_ref(
            model,
            &pair.prompt,
            &pair.prompt,
            max_new_characters,
            temperature,
            case_seed,
            None,
            true,
            projection_cache.as_ref(),
            false,
        )?;
        let trimmed_exact_match = pair.response.trim() == generated_response.trim();
        let whitespace_token_f1_percent =
            whitespace_token_overlap_f1_percent(&pair.response, &generated_response);
        if trimmed_exact_match {
            trimmed_exact_matches += 1;
        }
        summed_whitespace_token_f1 += whitespace_token_f1_percent;
        cases.push(SupervisedTokenGenerationEvaluationCase {
            conversation_index: conversation_index + 1,
            assistant_turn_index: assistant_turn_index + 1,
            prompt: pair.prompt.clone(),
            reference_response: pair.response.clone(),
            generated_response,
            trimmed_exact_match,
            whitespace_token_f1_percent,
        });
    }

    Ok(SupervisedTokenGenerationEvaluationReport {
        source_label: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "selected JSONL".into()),
        model_seed: model.seed,
        input_conversations: conversations.len(),
        test_conversations,
        available_test_assistant_turns: test_turns.len(),
        evaluated_assistant_turns,
        sampled_test_turns: test_turns.len() > evaluated_assistant_turns,
        trimmed_exact_matches,
        trimmed_exact_match_percent: trimmed_exact_matches as f32 * 100.0
            / evaluated_assistant_turns as f32,
        mean_whitespace_token_f1_percent: summed_whitespace_token_f1
            / evaluated_assistant_turns as f32,
        max_new_characters,
        temperature,
        sampling_seed,
        source_bytes_read,
        cases,
    })
}

fn whitespace_token_overlap_f1_percent(reference: &str, generated: &str) -> f32 {
    let reference_token_count = reference.split_whitespace().count();
    let generated_token_count = generated.split_whitespace().count();
    if reference_token_count == 0 || generated_token_count == 0 {
        return 0.0;
    }
    let mut remaining_reference_tokens = HashMap::<String, usize>::new();
    for token in reference.split_whitespace() {
        *remaining_reference_tokens
            .entry(token.to_string())
            .or_default() += 1;
    }
    let mut overlapping_tokens = 0usize;
    for token in generated.split_whitespace() {
        if let Some(remaining) = remaining_reference_tokens.get_mut(token) {
            if *remaining > 0 {
                *remaining -= 1;
                overlapping_tokens += 1;
            }
        }
    }
    if overlapping_tokens == 0 {
        return 0.0;
    }
    let precision = overlapping_tokens as f32 / generated_token_count as f32;
    let recall = overlapping_tokens as f32 / reference_token_count as f32;
    2.0 * precision * recall / (precision + recall) * 100.0
}

fn train_supervised_token_jsonl_inner(
    path: &Path,
    config: TokenTrainingConfig,
    initial_model: Option<SeededContextModel>,
    projection_mode: TanhRnnProjectionMode,
    cancellation: &AtomicBool,
    mut progress: impl FnMut(TrainingProgress),
) -> Result<SupervisedTokenTrainingReport, String> {
    validate_token_training_config(config)?;
    let (conversations, source_bytes_read) = read_supervised_jsonl(path)?;
    let (training_end, validation_end) =
        split_boundaries(conversations.len(), SplitPlan::SeedSearchThreeWay);
    let continued_from_existing_model = initial_model.is_some();
    if !continued_from_existing_model {
        let architecture = RecurrentCompositionConfig::from(RecurrentArchitectureConfig::default());
        validate_tanh_rnn_projection_mode(projection_mode, &architecture)?;
    }
    let (tokenizer_training_text, tokenizer_training_characters) = if continued_from_existing_model
    {
        (String::new(), 0)
    } else {
        supervised_tokenizer_training_text(&conversations[..training_end])
    };

    let mut model = match initial_model {
        Some(model) => {
            validate_model(&model)?;
            if model.tokenizer.is_none() || model.recurrent.is_none() {
                return Err(
                    "Supervised continuation requires a recurrent checkpoint with its BPE tokenizer."
                        .into(),
                );
            }
            if model.context_length != config.context_length {
                return Err("Continuation must keep the checkpoint's token context length.".into());
            }
            model
        }
        None => {
            if tokenizer_training_characters < 80 {
                return Err(
                    "Supervised training prefix needs at least 80 Unicode scalars to fit a BPE tokenizer."
                        .into(),
                );
            }
            let tokenizer = BpeTokenizer::train(
                &tokenizer_training_text,
                config.vocabulary_size,
                config.min_pair_frequency,
            )?;
            initialize_token_model(
                config.seed,
                config.context_length,
                tokenizer,
                projection_mode,
            )
        }
    };
    validate_model(&model)?;
    let tokenizer = model
        .tokenizer
        .as_ref()
        .expect("validated supervised token model carries a BPE tokenizer");
    let vocabulary_size = model.vocabulary.len();
    let (training_examples, training_response_tokens, training_assistant_turns) =
        supervised_response_examples(
            &conversations,
            tokenizer,
            model.context_length,
            0,
            training_end,
            model.context_buckets,
            vocabulary_size,
        )?;
    let (validation_examples, validation_response_tokens, validation_assistant_turns) =
        supervised_response_examples(
            &conversations,
            tokenizer,
            model.context_length,
            training_end,
            validation_end,
            model.context_buckets,
            vocabulary_size,
        )?;
    let (test_examples, test_response_tokens, test_assistant_turns) = supervised_response_examples(
        &conversations,
        tokenizer,
        model.context_length,
        validation_end,
        conversations.len(),
        model.context_buckets,
        vocabulary_size,
    )?;
    if training_examples.len() < 2 || validation_examples.is_empty() || test_examples.is_empty() {
        return Err(
            "Could not form non-empty supervised response-token train/validation/test splits."
                .into(),
        );
    }

    let initial_train_loss = evaluate_recurrent(&model, &training_examples).0;
    let (initial_validation_loss, initial_validation_accuracy_percent) =
        evaluate_recurrent(&model, &validation_examples);
    let mut final_train_loss = initial_train_loss;
    let mut final_validation_loss = initial_validation_loss;
    let mut final_validation_accuracy_percent = initial_validation_accuracy_percent;
    let mut epochs_completed = 0;
    let mut cancelled = false;
    let mut history = Vec::with_capacity(config.epochs);
    let mut order = (0..training_examples.len()).collect::<Vec<_>>();
    let mut shuffle_seed = 0x5355_5045_5256_495f_u64 ^ config.seed;
    for conversation in &conversations[..training_end] {
        for pair in &conversation.assistant_turns {
            for byte in pair.prompt.bytes().chain(pair.response.bytes()) {
                shuffle_seed = mix64(shuffle_seed ^ u64::from(byte));
            }
        }
    }
    let mut shuffle = SplitMix64(shuffle_seed);
    let started = Instant::now();

    for epoch in 0..config.epochs {
        if cancellation.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        for index in (1..order.len()).rev() {
            let other = shuffle.index(index + 1);
            order.swap(index, other);
        }
        for index in &order {
            train_recurrent_one(&mut model, &training_examples[*index], config.learning_rate);
        }
        (final_train_loss, _) = evaluate_recurrent(&model, &training_examples);
        (final_validation_loss, final_validation_accuracy_percent) =
            evaluate_recurrent(&model, &validation_examples);
        epochs_completed = epoch + 1;
        let elapsed_seconds = started.elapsed().as_secs_f64();
        let update = TrainingProgress {
            epoch: epoch + 1,
            epochs: config.epochs,
            train_loss: final_train_loss,
            validation_loss: final_validation_loss,
            validation_accuracy_percent: final_validation_accuracy_percent,
            elapsed_seconds,
            training_examples_per_second: training_examples.len() as f64 * (epoch + 1) as f64
                / elapsed_seconds.max(f64::EPSILON),
        };
        history.push(update.clone());
        progress(update);
    }

    cancelled |= cancellation.load(Ordering::Relaxed) && epochs_completed < config.epochs;
    let (final_test_loss, final_test_accuracy_percent) = evaluate_recurrent(&model, &test_examples);
    Ok(SupervisedTokenTrainingReport {
        model,
        continued_from_existing_model,
        epochs_completed,
        cancelled,
        training_conversations: training_end,
        validation_conversations: validation_end - training_end,
        test_conversations: conversations.len() - validation_end,
        training_assistant_turns,
        validation_assistant_turns,
        test_assistant_turns,
        training_response_tokens,
        validation_response_tokens,
        test_response_tokens,
        training_examples: training_examples.len(),
        validation_examples: validation_examples.len(),
        test_examples: test_examples.len(),
        tokenizer_training_characters,
        source_bytes_read,
        initial_train_loss,
        final_train_loss,
        initial_validation_loss,
        final_validation_loss,
        final_validation_accuracy_percent,
        final_test_loss,
        final_test_accuracy_percent,
        history,
    })
}

fn read_supervised_jsonl(path: &Path) -> Result<(Vec<SupervisedConversation>, usize), String> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| format!("Could not inspect supervised JSONL file: {error}"))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(
            "Supervised training requires a regular local JSONL file, not a folder or symlink."
                .into(),
        );
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|error| format!("Could not open supervised JSONL file: {error}"))?
        .take((MAX_SUPERVISED_JSONL_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read supervised JSONL file: {error}"))?;
    if bytes.len() > MAX_SUPERVISED_JSONL_BYTES {
        return Err(format!(
            "Supervised JSONL exceeds the {}-byte safety limit.",
            MAX_SUPERVISED_JSONL_BYTES
        ));
    }
    let source = std::str::from_utf8(&bytes)
        .map_err(|_| "Supervised JSONL must be valid UTF-8.".to_string())?;
    let mut conversations = Vec::new();
    let mut seen_prompts = HashSet::new();
    let mut expanded_characters = 0usize;
    for (line_index, line) in source.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        if conversations.len() >= MAX_SUPERVISED_CONVERSATIONS {
            return Err(format!(
                "Supervised JSONL is limited to {MAX_SUPERVISED_CONVERSATIONS} conversation records."
            ));
        }
        let line_number = line_index + 1;
        let value: Value = serde_json::from_str(line)
            .map_err(|error| format!("Invalid supervised JSON on line {line_number}: {error}"))?;
        let conversation = parse_supervised_conversation(&value, line_number)?;
        for pair in &conversation.assistant_turns {
            if !seen_prompts.insert(pair.prompt.trim().to_string()) {
                return Err(format!(
                    "Duplicate supervised prompt on line {line_number}; exact prompts must be unique to keep chronological held-out splits clean."
                ));
            }
            expanded_characters = expanded_characters
                .checked_add(pair.prompt.chars().count())
                .and_then(|count| count.checked_add(pair.response.chars().count()))
                .ok_or_else(|| {
                    "Supervised dataset expansion exceeded its safety bound.".to_string()
                })?;
            if expanded_characters > MAX_SUPERVISED_EXPANDED_CHARS {
                return Err(format!(
                    "Expanded supervised prompts/responses exceed the {}-character safety limit.",
                    MAX_SUPERVISED_EXPANDED_CHARS
                ));
            }
        }
        conversations.push(conversation);
    }
    if conversations.len() < MIN_SUPERVISED_CONVERSATIONS {
        return Err(format!(
            "Supervised JSONL needs at least {MIN_SUPERVISED_CONVERSATIONS} conversation records for chronological train/validation/test splits."
        ));
    }
    Ok((conversations, bytes.len()))
}

fn parse_supervised_conversation(
    value: &Value,
    line_number: usize,
) -> Result<SupervisedConversation, String> {
    let object = value.as_object().ok_or_else(|| {
        format!("Supervised JSONL line {line_number} must contain one JSON object.")
    })?;
    if let Some(messages_value) = object.get("messages") {
        let messages = messages_value
            .as_array()
            .ok_or_else(|| format!("The messages field on line {line_number} must be an array."))?;
        if !(2..=MAX_SUPERVISED_MESSAGES_PER_CONVERSATION).contains(&messages.len()) {
            return Err(format!(
                "Conversation on line {line_number} must contain 2–{MAX_SUPERVISED_MESSAGES_PER_CONVERSATION} messages."
            ));
        }
        let mut transcript = String::new();
        let mut transcript_characters = 0usize;
        let mut assistant_turns = Vec::new();
        let mut saw_user = false;
        for message in messages {
            let role = message.get("role").and_then(Value::as_str).ok_or_else(|| {
                format!("Every message on line {line_number} needs a string role.")
            })?;
            if !matches!(role, "system" | "user" | "assistant") {
                return Err(format!(
                    "Unsupported role {role:?} on line {line_number}; use system, user, or assistant."
                ));
            }
            let content = message
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    format!("Every message on line {line_number} needs string content.")
                })?;
            let content_characters = content.chars().count();
            if content.trim().is_empty() || content_characters > MAX_SUPERVISED_MESSAGE_CHARS {
                return Err(format!(
                    "Message content on line {line_number} must be non-empty and at most {MAX_SUPERVISED_MESSAGE_CHARS} Unicode scalars."
                ));
            }
            let role_prefix = if transcript.is_empty() {
                format!("{role}: ")
            } else {
                format!("\n{role}: ")
            };
            let next_characters = transcript_characters
                .checked_add(role_prefix.chars().count())
                .and_then(|count| count.checked_add(content_characters))
                .ok_or_else(|| "Conversation text exceeded its safety bound.".to_string())?;
            if next_characters > MAX_SUPERVISED_CONVERSATION_CHARS {
                return Err(format!(
                    "Conversation on line {line_number} exceeds {MAX_SUPERVISED_CONVERSATION_CHARS} Unicode scalars."
                ));
            }
            if role == "assistant" {
                if !saw_user {
                    return Err(format!(
                        "Assistant messages on line {line_number} must follow at least one user message."
                    ));
                }
                let prompt = format!("{transcript}{role_prefix}");
                if prompt.chars().count() > MAX_SUPERVISED_PROMPT_CHARS {
                    return Err(format!(
                        "Assistant prompt on line {line_number} exceeds {MAX_SUPERVISED_PROMPT_CHARS} Unicode scalars."
                    ));
                }
                assistant_turns.push(PromptResponsePair {
                    prompt,
                    response: content.to_string(),
                });
            }
            if role == "user" {
                saw_user = true;
            }
            transcript.push_str(&role_prefix);
            transcript.push_str(content);
            transcript_characters = next_characters;
        }
        if !saw_user || assistant_turns.is_empty() {
            return Err(format!(
                "Conversation on line {line_number} needs at least one user message and one assistant response."
            ));
        }
        return Ok(SupervisedConversation {
            assistant_turns,
            tokenizer_text: transcript,
        });
    }

    let prompt = object
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            format!("JSONL line {line_number} needs a string prompt or messages array.")
        })?;
    let response = object
        .get("response")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("JSONL line {line_number} needs a string response."))?;
    if prompt.trim().is_empty()
        || prompt.chars().count() > MAX_SUPERVISED_PROMPT_CHARS
        || response.trim().is_empty()
        || response.chars().count() > MAX_SUPERVISED_RESPONSE_CHARS
    {
        return Err(format!(
            "Prompt/response on line {line_number} must be non-empty; limits are {MAX_SUPERVISED_PROMPT_CHARS} prompt scalars and {MAX_SUPERVISED_RESPONSE_CHARS} response scalars."
        ));
    }
    let tokenizer_text = format!("{prompt}\n{response}");
    Ok(SupervisedConversation {
        assistant_turns: vec![PromptResponsePair {
            prompt: prompt.to_string(),
            response: response.to_string(),
        }],
        tokenizer_text,
    })
}

fn supervised_tokenizer_training_text(
    training_conversations: &[SupervisedConversation],
) -> (String, usize) {
    let mut text = String::new();
    let mut remaining = crate::tokenizer::MAX_BPE_TRAINING_CHARS;
    for conversation in training_conversations {
        if remaining == 0 {
            break;
        }
        for character in conversation.tokenizer_text.chars().take(remaining) {
            text.push(character);
        }
        let used = conversation.tokenizer_text.chars().count().min(remaining);
        remaining -= used;
        if remaining > 0 {
            text.push('\n');
            remaining -= 1;
        }
    }
    let trained_characters = crate::tokenizer::MAX_BPE_TRAINING_CHARS - remaining;
    (text, trained_characters)
}

fn supervised_response_examples(
    conversations: &[SupervisedConversation],
    tokenizer: &BpeTokenizer,
    context_length: usize,
    conversation_start: usize,
    conversation_end: usize,
    context_buckets: usize,
    vocabulary_size: usize,
) -> Result<(Vec<RecurrentExample>, usize, usize), String> {
    let mut encoded_pairs = Vec::<(Vec<usize>, Vec<usize>)>::new();
    let mut response_tokens = 0usize;
    let mut assistant_turns = 0usize;
    for conversation in conversations
        .get(conversation_start..conversation_end)
        .ok_or_else(|| "Supervised conversation split bounds are invalid.".to_string())?
    {
        for pair in &conversation.assistant_turns {
            let prompt_ids = tokenizer.encode_suffix(&pair.prompt, context_length);
            let response_ids = tokenizer.encode(&pair.response);
            if response_ids.is_empty() {
                return Err(
                    "A supervised assistant response produced no BPE target tokens.".into(),
                );
            }
            response_tokens = response_tokens
                .checked_add(response_ids.len())
                .ok_or_else(|| {
                    "Supervised response-token count exceeded its safety bound.".to_string()
                })?;
            assistant_turns += 1;
            encoded_pairs.push((prompt_ids, response_ids));
        }
    }
    if response_tokens == 0 {
        return Err("Supervised split contains no assistant response tokens.".into());
    }
    let stride = response_tokens.div_ceil(MAX_EXAMPLES_PER_SPLIT).max(1);
    let mut examples = Vec::with_capacity(response_tokens.min(MAX_EXAMPLES_PER_SPLIT));
    let mut response_index_global = 0usize;
    for (prompt_ids, response_ids) in &encoded_pairs {
        for (response_index, target) in response_ids.iter().copied().enumerate() {
            if response_index_global % stride == 0 {
                let prefix_length = prompt_ids.len() + response_index;
                let context_start = prefix_length.saturating_sub(context_length);
                let mut context_ids = Vec::with_capacity(prefix_length.min(context_length));
                if context_start < prompt_ids.len() {
                    context_ids.extend_from_slice(&prompt_ids[context_start..]);
                    context_ids.extend_from_slice(&response_ids[..response_index]);
                } else {
                    let response_start = context_start - prompt_ids.len();
                    context_ids.extend_from_slice(&response_ids[response_start..response_index]);
                }
                let context_bucket = context_bucket(
                    &context_ids,
                    context_length,
                    context_buckets,
                    vocabulary_size,
                );
                examples.push(RecurrentExample {
                    context_ids,
                    context_bucket,
                    target,
                });
            }
            response_index_global += 1;
        }
    }
    Ok((examples, response_tokens, assistant_turns))
}

fn train_tokenized_corpus_file_inner(
    path: &Path,
    config: TokenTrainingConfig,
    initial_model: Option<SeededContextModel>,
    projection_mode: TanhRnnProjectionMode,
    cancellation: &AtomicBool,
    mut progress: impl FnMut(TrainingProgress),
) -> Result<TokenTrainingReport, String> {
    validate_token_training_config(config)?;

    let corpus_source = read_corpus_source(path)?;
    let source_truncated = corpus_source.truncated || corpus_source.bytes.len() > MAX_CORPUS_BYTES;
    let mut bytes = corpus_source.bytes;
    bytes.truncate(MAX_CORPUS_BYTES);
    let source_bytes_read = bytes.len();
    let source = String::from_utf8_lossy(&bytes).into_owned();
    let characters = source.chars().collect::<Vec<_>>();
    if characters.len() < 80 {
        return Err("Token training corpus needs at least 80 Unicode scalars.".into());
    }
    let (training_end, validation_end) =
        split_boundaries(characters.len(), SplitPlan::SeedSearchThreeWay);
    let training_text = characters[..training_end].iter().collect::<String>();
    let validation_text = characters[training_end..validation_end]
        .iter()
        .collect::<String>();
    let test_text = characters[validation_end..].iter().collect::<String>();

    let continued_from_existing_model = initial_model.is_some();
    if !continued_from_existing_model {
        let architecture = RecurrentCompositionConfig::from(RecurrentArchitectureConfig::default());
        validate_tanh_rnn_projection_mode(projection_mode, &architecture)?;
    }
    let (tokenizer_training_text, tokenizer_training_characters) = if continued_from_existing_model
    {
        (String::new(), 0)
    } else {
        let text = training_text
            .chars()
            .take(crate::tokenizer::MAX_BPE_TRAINING_CHARS)
            .collect::<String>();
        let characters = text.chars().count();
        (text, characters)
    };
    let mut model = match initial_model {
        Some(model) => {
            validate_model(&model)?;
            if model.tokenizer.is_none() || model.recurrent.is_none() {
                return Err(
                    "Continuation requires a recurrent checkpoint with its BPE tokenizer.".into(),
                );
            }
            if model.context_length != config.context_length {
                return Err("Continuation must keep the checkpoint's token context length.".into());
            }
            model
        }
        None => {
            let tokenizer = BpeTokenizer::train(
                &tokenizer_training_text,
                config.vocabulary_size,
                config.min_pair_frequency,
            )?;
            initialize_token_model(
                config.seed,
                config.context_length,
                tokenizer,
                projection_mode,
            )
        }
    };
    validate_model(&model)?;
    let tokenizer = model
        .tokenizer
        .as_ref()
        .expect("validated BPE model carries its tokenizer");
    let training_token_ids = tokenizer.encode(&training_text);
    let validation_token_ids = tokenizer.encode(&validation_text);
    let test_token_ids = tokenizer.encode(&test_text);
    if training_token_ids.len() < 3 || validation_token_ids.is_empty() || test_token_ids.is_empty()
    {
        return Err(
            "The BPE tokenizer did not form non-empty train/validation/test splits.".into(),
        );
    }
    let training_tokens = training_token_ids.len();
    let validation_tokens = validation_token_ids.len();
    let test_tokens = test_token_ids.len();
    let mut all_token_ids = training_token_ids;
    let training_end = all_token_ids.len();
    all_token_ids.extend(validation_token_ids);
    let validation_end = all_token_ids.len();
    all_token_ids.extend(test_token_ids);
    let vocabulary_size = model.vocabulary.len();
    let training_examples = sample_recurrent_examples(
        &all_token_ids,
        1,
        training_end,
        model.context_length,
        model.context_buckets,
        vocabulary_size,
    );
    let validation_examples = sample_recurrent_examples(
        &all_token_ids,
        training_end,
        validation_end,
        model.context_length,
        model.context_buckets,
        vocabulary_size,
    );
    let test_examples = sample_recurrent_examples(
        &all_token_ids,
        validation_end,
        all_token_ids.len(),
        model.context_length,
        model.context_buckets,
        vocabulary_size,
    );
    if training_examples.len() < 2 || validation_examples.is_empty() || test_examples.is_empty() {
        return Err(
            "Could not form non-empty token training, validation, and test examples.".into(),
        );
    }

    let initial_train_loss = evaluate_recurrent(&model, &training_examples).0;
    let (initial_validation_loss, initial_validation_accuracy_percent) =
        evaluate_recurrent(&model, &validation_examples);
    let mut final_train_loss = initial_train_loss;
    let mut final_validation_loss = initial_validation_loss;
    let mut final_validation_accuracy_percent = initial_validation_accuracy_percent;
    let mut epochs_completed = 0;
    let mut cancelled = false;
    let mut history = Vec::with_capacity(config.epochs);
    let mut order = (0..training_examples.len()).collect::<Vec<_>>();
    let shuffle_seed = training_text
        .bytes()
        .fold(0x4250_455f_5452_4149 ^ config.seed, |state, byte| {
            mix64(state ^ u64::from(byte))
        });
    let mut shuffle = SplitMix64(shuffle_seed);
    let started = Instant::now();

    for epoch in 0..config.epochs {
        if cancellation.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        for index in (1..order.len()).rev() {
            let other = shuffle.index(index + 1);
            order.swap(index, other);
        }
        for index in &order {
            train_recurrent_one(&mut model, &training_examples[*index], config.learning_rate);
        }
        (final_train_loss, _) = evaluate_recurrent(&model, &training_examples);
        (final_validation_loss, final_validation_accuracy_percent) =
            evaluate_recurrent(&model, &validation_examples);
        epochs_completed = epoch + 1;
        let elapsed_seconds = started.elapsed().as_secs_f64();
        let report = TrainingProgress {
            epoch: epoch + 1,
            epochs: config.epochs,
            train_loss: final_train_loss,
            validation_loss: final_validation_loss,
            validation_accuracy_percent: final_validation_accuracy_percent,
            elapsed_seconds,
            training_examples_per_second: training_examples.len() as f64 * (epoch + 1) as f64
                / elapsed_seconds.max(f64::EPSILON),
        };
        history.push(report.clone());
        progress(report);
    }

    cancelled |= cancellation.load(Ordering::Relaxed) && epochs_completed < config.epochs;
    let (final_test_loss, final_test_accuracy_percent) = evaluate_recurrent(&model, &test_examples);
    Ok(TokenTrainingReport {
        model,
        continued_from_existing_model,
        epochs_completed,
        cancelled,
        training_tokens,
        validation_tokens,
        test_tokens,
        training_examples: training_examples.len(),
        validation_examples: validation_examples.len(),
        test_examples: test_examples.len(),
        tokenizer_training_characters,
        source_bytes_read,
        source_files_read: corpus_source.files_read,
        source_truncated,
        initial_train_loss,
        final_train_loss,
        initial_validation_loss,
        final_validation_loss,
        final_validation_accuracy_percent,
        final_test_loss,
        final_test_accuracy_percent,
        history,
    })
}

/// Train the minimal differentiable recurrent/embedding prototype, then optionally evolve its
/// procedural readout seed. Both phases use one bounded corpus snapshot and a chronological
/// 70/15/15 split.
#[cfg(test)]
pub fn run_two_phase_pretraining_cancellable(
    path: &Path,
    config: TwoPhaseTrainingConfig,
    cancellation: &AtomicBool,
    progress: impl FnMut(TwoPhaseProgress),
) -> Result<TwoPhasePretrainingReport, String> {
    run_two_phase_pretraining_with_architecture_cancellable(
        path,
        config,
        RecurrentArchitectureConfig::default(),
        cancellation,
        progress,
    )
}

#[cfg(test)]
pub fn run_two_phase_pretraining_with_architecture_cancellable(
    path: &Path,
    config: TwoPhaseTrainingConfig,
    recurrent_architecture: RecurrentArchitectureConfig,
    cancellation: &AtomicBool,
    progress: impl FnMut(TwoPhaseProgress),
) -> Result<TwoPhasePretrainingReport, String> {
    run_two_phase_pretraining_with_composition_cancellable(
        path,
        config,
        recurrent_architecture.into(),
        cancellation,
        progress,
    )
}

pub fn run_two_phase_pretraining_with_composition_cancellable(
    path: &Path,
    config: TwoPhaseTrainingConfig,
    recurrent_architecture: RecurrentCompositionConfig,
    cancellation: &AtomicBool,
    progress: impl FnMut(TwoPhaseProgress),
) -> Result<TwoPhasePretrainingReport, String> {
    run_two_phase_pretraining_with_composition_and_projection_mode_cancellable(
        path,
        config,
        recurrent_architecture,
        TanhRnnProjectionMode::Dense,
        cancellation,
        progress,
    )
}

/// Opt-in staged training with seed-regenerated tanh-RNN bases and trainable low-rank residuals.
/// The legacy entry point above remains dense by default for checkpoint and behavior compatibility.
pub fn run_two_phase_pretraining_with_composition_and_projection_mode_cancellable(
    path: &Path,
    config: TwoPhaseTrainingConfig,
    recurrent_architecture: RecurrentCompositionConfig,
    projection_mode: TanhRnnProjectionMode,
    cancellation: &AtomicBool,
    mut progress: impl FnMut(TwoPhaseProgress),
) -> Result<TwoPhasePretrainingReport, String> {
    recurrent_architecture.validate()?;
    validate_tanh_rnn_projection_mode(projection_mode, &recurrent_architecture)?;
    if config.evolve_seed {
        if !(1..=8).contains(&config.evolution_candidates) {
            return Err("Seed evolution must use between 1 and 8 candidates.".into());
        }
        if !(1..=4).contains(&config.epochs_per_evolution_candidate) {
            return Err("Each seed candidate must use between 1 and 4 epochs.".into());
        }
    }
    let source = read_corpus_source(path)?;
    let snapshot = source.bytes;
    let mut warmup = train_corpus_file_inner_with_composition_and_projection_mode(
        TrainingRequest {
            path,
            corpus_snapshot: Some(&snapshot),
            epochs: config.warmup_epochs,
            seed: config.seed,
            learning_rate: config.learning_rate,
            context_length: config.context_length,
            split_plan: SplitPlan::SeedSearchThreeWayRecurrent,
            initial_model: None,
            cancellation: Some(cancellation),
        },
        recurrent_architecture.clone(),
        projection_mode,
        |update| progress(TwoPhaseProgress::Warmup(update)),
    )?;
    warmup.source_bytes_read = snapshot.len();
    warmup.source_files_read = source.files_read;
    warmup.source_truncated = source.truncated;

    // The opt-in experiment pays for a second, same-seed/same-split dense training run so its
    // held-out comparison reflects the constrained parameterization, not just weight materialization.
    let dense_control_training = if matches!(
        projection_mode,
        TanhRnnProjectionMode::SeededLowRankResidual { .. }
    ) && !warmup.cancelled
    {
        let mut dense = train_corpus_file_inner_with_composition_and_projection_mode(
            TrainingRequest {
                path,
                corpus_snapshot: Some(&snapshot),
                epochs: config.warmup_epochs,
                seed: config.seed,
                learning_rate: config.learning_rate,
                context_length: config.context_length,
                split_plan: SplitPlan::SeedSearchThreeWayRecurrent,
                initial_model: None,
                cancellation: Some(cancellation),
            },
            recurrent_architecture.clone(),
            TanhRnnProjectionMode::Dense,
            |update| progress(TwoPhaseProgress::DenseProjectionControl(update)),
        )?;
        dense.source_bytes_read = snapshot.len();
        dense.source_files_read = source.files_read;
        dense.source_truncated = source.truncated;
        Some(dense)
    } else {
        None
    };

    let (warmup_test, independent_test_examples) =
        evaluate_seed_search_test(&snapshot, &warmup.model)?;
    let dense_tanh_rnn_projection_control = if let Some(dense) = dense_control_training {
        let (test, test_examples) = evaluate_seed_search_test(&snapshot, &dense.model)?;
        if test_examples != independent_test_examples {
            return Err(
                "Dense projection control produced a different independent-test split.".into(),
            );
        }
        Some(TanhRnnProjectionDenseControlReport {
            epochs_completed: dense.epochs_completed,
            cancelled: dense.cancelled,
            training_examples: dense.training_examples,
            validation_examples: dense.validation_examples,
            final_validation_loss: dense.final_validation_loss,
            final_validation_accuracy_percent: dense.final_validation_accuracy_percent,
            storage: dense.model.seed_weight_storage_profile(),
            independent_test_examples: test_examples,
            test,
        })
    } else {
        None
    };
    let tanh_rnn_projection_benchmark = if matches!(
        projection_mode,
        TanhRnnProjectionMode::SeededLowRankResidual { .. }
    ) {
        benchmark_seeded_tanh_rnn_projection_inference(&warmup.model, 4)?
    } else {
        None
    };

    let (evolution, evolution_error) =
        if config.evolve_seed && !warmup.cancelled && !cancellation.load(Ordering::Relaxed) {
            let warmup_evaluation = WarmupEvaluation {
                report: &warmup,
                test: warmup_test.clone(),
                test_examples: independent_test_examples,
            };
            match evolve_seed_from_warmup_snapshot(
                path,
                &snapshot,
                &warmup_evaluation,
                config,
                cancellation,
                |status| progress(TwoPhaseProgress::Evolution(status)),
            ) {
                Ok(report) => (Some(report), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };

    Ok(TwoPhasePretrainingReport {
        warmup,
        independent_test_examples,
        warmup_test,
        tanh_rnn_projection_benchmark,
        dense_tanh_rnn_projection_control,
        evolution,
        evolution_error,
    })
}

/// Compare fixed-seed readout training with SPSA-style and evolutionary searches over a u64 seed.
/// Every seed candidate is trained from scratch for the same bounded number of SGD epochs.
pub fn compare_seed_optimizers_on_corpus(
    path: &Path,
    config: SeedOptimizerComparisonConfig,
    cancellation: &AtomicBool,
    mut progress: impl FnMut(String),
) -> Result<SeedOptimizerComparisonReport, String> {
    let SeedOptimizerComparisonConfig {
        initial_seed,
        candidates_per_optimizer,
        epochs_per_candidate,
        learning_rate,
        context_length,
    } = config;
    if !(2..=8).contains(&candidates_per_optimizer) || !candidates_per_optimizer.is_multiple_of(2) {
        return Err(
            "Candidate budget must be an even number between 2 and 8 per optimizer.".into(),
        );
    }
    if !(1..=4).contains(&epochs_per_candidate) {
        return Err("Candidate training must use between 1 and 4 epochs.".into());
    }
    let corpus_snapshot = read_corpus_source(path)?.bytes;
    let fit_config = |seed| CorpusFitConfig {
        seed,
        epochs: epochs_per_candidate,
        learning_rate,
        context_length,
    };

    let baseline_run = train_corpus_snapshot_cancellable(
        path,
        &corpus_snapshot,
        fit_config(initial_seed),
        cancellation,
        |_| {},
    )?;
    if baseline_run.cancelled || baseline_run.epochs_completed != epochs_per_candidate {
        return Err("Seed comparison cancelled before the fixed-seed baseline completed.".into());
    }
    let baseline = candidate_evaluation(&baseline_run);
    let baseline_model = baseline_run.model;
    progress(format!(
        "Fixed-seed baseline · seed {:016x} · selection-validation loss {:.3}",
        baseline.seed, baseline.validation_loss
    ));

    let mut spsa = SeedOptimizerMethodReport {
        best: baseline.clone(),
        best_model: baseline_model.clone(),
        candidates: Vec::with_capacity(candidates_per_optimizer),
        steps_completed: 0,
    };
    let mut evolutionary = SeedOptimizerMethodReport {
        best: baseline.clone(),
        best_model: baseline_model.clone(),
        candidates: Vec::with_capacity(candidates_per_optimizer),
        steps_completed: 0,
    };
    let mut total_candidate_fits = 1;
    let mut cancelled = false;

    // The actual generator seed is discrete. SPSA operates on 64 relaxed bit logits, then
    // projects each perturbed point back to a u64 before evaluating the procedural model.
    let mut spsa_rng = SplitMix64(initial_seed ^ 0x5350_5341_5f53_4545);
    let mut seed_logits = (0..u64::BITS)
        .map(|bit| {
            let margin = ((spsa_rng.next() % 1000 + 1) as f32) / 1000.0;
            if initial_seed & (1_u64 << bit) != 0 {
                margin
            } else {
                -margin
            }
        })
        .collect::<Vec<_>>();
    let perturbation = 0.25_f32;
    let step_size = 0.05_f32;
    let spsa_iterations = candidates_per_optimizer / 2;

    for iteration in 0..spsa_iterations {
        if cancellation.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let direction = (0..u64::BITS)
            .map(|_| if spsa_rng.next() & 1 == 0 { -1.0 } else { 1.0 })
            .collect::<Vec<f32>>();
        let plus_seed = project_seed_logits(&seed_logits, &direction, perturbation);
        let minus_seed = project_seed_logits(&seed_logits, &direction, -perturbation);

        let plus_run = train_corpus_snapshot_cancellable(
            path,
            &corpus_snapshot,
            fit_config(plus_seed),
            cancellation,
            |_| {},
        )?;
        if plus_run.cancelled || plus_run.epochs_completed != epochs_per_candidate {
            cancelled = true;
            break;
        }
        let plus = candidate_evaluation(&plus_run);
        spsa.candidates.push(plus.clone());
        total_candidate_fits += 1;
        if plus.validation_loss < spsa.best.validation_loss {
            spsa.best = plus.clone();
            spsa.best_model = plus_run.model;
        }
        progress(format!(
            "SPSA iteration {}/{} · + candidate seed {:016x} · selection-validation loss {:.3} · best {:.3}",
            iteration + 1,
            spsa_iterations,
            plus.seed,
            plus.validation_loss,
            spsa.best.validation_loss
        ));
        if cancellation.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        let minus_run = train_corpus_snapshot_cancellable(
            path,
            &corpus_snapshot,
            fit_config(minus_seed),
            cancellation,
            |_| {},
        )?;
        if minus_run.cancelled || minus_run.epochs_completed != epochs_per_candidate {
            cancelled = true;
            break;
        }
        let minus = candidate_evaluation(&minus_run);
        spsa.candidates.push(minus.clone());
        total_candidate_fits += 1;
        if minus.validation_loss < spsa.best.validation_loss {
            spsa.best = minus.clone();
            spsa.best_model = minus_run.model;
        }

        let loss_difference = plus.validation_loss - minus.validation_loss;
        for (logit, direction) in seed_logits.iter_mut().zip(&direction) {
            let estimated_gradient = loss_difference / (2.0 * perturbation) * direction;
            *logit = (*logit - step_size * estimated_gradient).clamp(-1.0, 1.0);
        }
        spsa.steps_completed += 1;
        progress(format!(
            "SPSA iteration {}/{} complete · best selection-validation loss {:.3}",
            iteration + 1,
            spsa_iterations,
            spsa.best.validation_loss
        ));
        if cancellation.load(Ordering::Relaxed) && iteration + 1 < spsa_iterations {
            cancelled = true;
            break;
        }
    }

    if !cancelled {
        let mut evolutionary_rng = SplitMix64(initial_seed ^ 0x4556_4f4c_5554_494f);
        for candidate_index in 0..candidates_per_optimizer {
            if cancellation.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let candidate_seed = mutate_seed_bits(evolutionary.best.seed, &mut evolutionary_rng);
            let candidate_run = train_corpus_snapshot_cancellable(
                path,
                &corpus_snapshot,
                fit_config(candidate_seed),
                cancellation,
                |_| {},
            )?;
            if candidate_run.cancelled || candidate_run.epochs_completed != epochs_per_candidate {
                cancelled = true;
                break;
            }
            let candidate = candidate_evaluation(&candidate_run);
            evolutionary.candidates.push(candidate.clone());
            total_candidate_fits += 1;
            if candidate.validation_loss < evolutionary.best.validation_loss {
                evolutionary.best = candidate.clone();
                evolutionary.best_model = candidate_run.model;
            }
            evolutionary.steps_completed += 1;
            progress(format!(
                "Evolution candidate {}/{} · seed {:016x} · selection-validation loss {:.3} · best {:.3}",
                candidate_index + 1,
                candidates_per_optimizer,
                candidate.seed,
                candidate.validation_loss,
                evolutionary.best.validation_loss
            ));
            if cancellation.load(Ordering::Relaxed)
                && candidate_index + 1 < candidates_per_optimizer
            {
                cancelled = true;
                break;
            }
        }
    }

    let (baseline_test, test_examples) =
        evaluate_seed_search_test(&corpus_snapshot, &baseline_model)?;
    let (spsa_test, spsa_test_examples) =
        evaluate_seed_search_test(&corpus_snapshot, &spsa.best_model)?;
    let (evolutionary_test, evolutionary_test_examples) =
        evaluate_seed_search_test(&corpus_snapshot, &evolutionary.best_model)?;
    if test_examples != spsa_test_examples || test_examples != evolutionary_test_examples {
        return Err(
            "Seed-search finalists produced inconsistent final-test example counts.".into(),
        );
    }

    Ok(SeedOptimizerComparisonReport {
        baseline,
        baseline_model,
        spsa,
        evolutionary,
        candidates_per_optimizer,
        epochs_per_candidate,
        total_candidate_fits,
        cancelled,
        independent_test: SeedOptimizerIndependentTestReport {
            examples: test_examples,
            baseline: baseline_test,
            spsa_best: spsa_test,
            evolutionary_best: evolutionary_test,
        },
    })
}

fn evolve_seed_from_warmup_snapshot(
    path: &Path,
    corpus_snapshot: &[u8],
    warmup_evaluation: &WarmupEvaluation<'_>,
    config: TwoPhaseTrainingConfig,
    cancellation: &AtomicBool,
    mut progress: impl FnMut(String),
) -> Result<SeedEvolutionReport, String> {
    let warmup = warmup_evaluation.report;
    let warmup_test = warmup_evaluation.test.clone();
    let test_examples = warmup_evaluation.test_examples;
    let candidates_requested = config.evolution_candidates;
    let epochs_per_candidate = config.epochs_per_evolution_candidate;
    let warmup_baseline = candidate_evaluation(warmup);
    let mut evolutionary = SeedOptimizerMethodReport {
        best: warmup_baseline.clone(),
        best_model: warmup.model.clone(),
        candidates: Vec::with_capacity(candidates_requested),
        steps_completed: 0,
    };
    let mut rng = SplitMix64(warmup.model.seed ^ 0x4556_4f4c_5554_494f);
    let mut total_candidate_fits = 0;
    let mut cancelled = cancellation.load(Ordering::Relaxed);

    for candidate_index in 0..candidates_requested {
        if cancellation.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let candidate_model = mutate_model_seed(&evolutionary.best_model, &mut rng);
        let candidate_seed = candidate_model.seed;
        let candidate_run = train_corpus_file_inner(
            TrainingRequest {
                path,
                corpus_snapshot: Some(corpus_snapshot),
                epochs: epochs_per_candidate,
                seed: candidate_seed,
                learning_rate: config.learning_rate,
                context_length: candidate_model.context_length,
                split_plan: SplitPlan::SeedSearchThreeWay,
                initial_model: Some(candidate_model),
                cancellation: Some(cancellation),
            },
            |update| {
                progress(format!(
                    "Evolution candidate {}/{} · epoch {}/{} · selection-validation loss {:.3} · {:.1} examples/s",
                    candidate_index + 1,
                    candidates_requested,
                    update.epoch,
                    update.epochs,
                    update.validation_loss,
                    update.training_examples_per_second
                ));
            },
        )?;
        if candidate_run.cancelled || candidate_run.epochs_completed != epochs_per_candidate {
            cancelled = true;
            break;
        }
        let candidate = candidate_evaluation(&candidate_run);
        evolutionary.candidates.push(candidate.clone());
        total_candidate_fits += 1;
        if candidate.validation_loss < evolutionary.best.validation_loss {
            evolutionary.best = candidate.clone();
            evolutionary.best_model = candidate_run.model;
        }
        evolutionary.steps_completed += 1;
        progress(format!(
            "Evolution candidate {}/{} complete · seed {:016x} · selection-validation loss {:.3} · best {:.3}",
            candidate_index + 1,
            candidates_requested,
            candidate.seed,
            candidate.validation_loss,
            evolutionary.best.validation_loss
        ));
    }

    let (evolved_test, evolved_test_examples) =
        evaluate_seed_search_test(corpus_snapshot, &evolutionary.best_model)?;
    if test_examples != evolved_test_examples {
        return Err("Warmup and evolved models produced inconsistent final-test counts.".into());
    }

    Ok(SeedEvolutionReport {
        warmup_baseline,
        warmup_model: warmup.model.clone(),
        evolutionary,
        candidates_requested,
        epochs_per_candidate,
        total_candidate_fits,
        cancelled,
        independent_test_examples: test_examples,
        warmup_test,
        evolved_test,
    })
}

fn candidate_evaluation(report: &TrainingReport) -> SeedCandidateEvaluation {
    SeedCandidateEvaluation {
        seed: report.model.seed,
        validation_loss: report.final_validation_loss,
        validation_accuracy_percent: report.final_validation_accuracy_percent,
        epochs_completed: report.epochs_completed,
    }
}

fn evaluate_seed_search_test(
    corpus_snapshot: &[u8],
    model: &SeededContextModel,
) -> Result<(SeedOptimizerTestCandidate, usize), String> {
    validate_model(model)?;
    if model.tokenizer.is_some() {
        return Err(
            "Seed-search test scoring currently supports character-level checkpoints only.".into(),
        );
    }
    let source = normalize_seed_search_corpus(
        &corpus_snapshot[..corpus_snapshot.len().min(MAX_CORPUS_BYTES)],
    );
    let characters = source.chars().collect::<Vec<_>>();
    if characters.len() < 80 {
        return Err("Corpus needs at least 80 characters for the independent test split.".into());
    }
    let (_, test_start) = split_boundaries(characters.len(), SplitPlan::SeedSearchThreeWay);
    let vocabulary = vocabulary_from_model(model);
    let token_ids = characters
        .iter()
        .map(|character| {
            vocabulary
                .id_by_character
                .get(character)
                .copied()
                .unwrap_or(0)
        })
        .collect::<Vec<_>>();
    let (loss, accuracy_percent, example_count) = if model.recurrent.is_some() {
        let examples = sample_recurrent_examples(
            &token_ids,
            test_start,
            token_ids.len(),
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        );
        if examples.is_empty() {
            return Err("Could not form final-test examples from the bounded corpus.".into());
        }
        let (loss, accuracy) = evaluate_recurrent(model, &examples);
        (loss, accuracy, examples.len())
    } else {
        let examples = sample_context_examples(
            &token_ids,
            test_start,
            token_ids.len(),
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        );
        if examples.is_empty() {
            return Err("Could not form final-test examples from the bounded corpus.".into());
        }
        let (loss, accuracy) = evaluate(model, &examples);
        (loss, accuracy, examples.len())
    };
    if example_count == 0 {
        return Err("Could not form final-test examples from the bounded corpus.".into());
    }
    Ok((
        SeedOptimizerTestCandidate {
            seed: model.seed,
            loss,
            accuracy_percent,
        },
        example_count,
    ))
}

const MAX_AUTO_LEARN_REGRESSION_EXAMPLES: usize = 512;
const MIN_AUTO_LEARN_REGRESSION_EXAMPLES: usize = 32;

/// Compare an in-memory seed-only candidate against a separate regression corpus. The final
/// chronological 15% is evaluated, and at most 512 evenly spaced examples are used so runtime is
/// bounded even for the largest accepted corpus. The caller must keep this corpus out of training.
pub fn evaluate_seed_candidate_on_regression_set(
    regression_corpus: &Path,
    baseline: &SeededContextModel,
    candidate: &SeededContextModel,
) -> Result<AutoLearnQualityReport, String> {
    validate_model(baseline)?;
    validate_model(candidate)?;
    if baseline.tokenizer.is_some() || candidate.tokenizer.is_some() {
        return Err(
            "Auto-Learn regression scoring currently supports character-level checkpoints only."
                .into(),
        );
    }
    if baseline.seed == candidate.seed {
        return Err(
            "Auto-Learn candidate must have a seed different from the active model.".into(),
        );
    }
    let mut expected_candidate = baseline.clone();
    expected_candidate.seed = candidate.seed;
    if expected_candidate != *candidate {
        return Err("Auto-Learn accepts seed-only candidates; other model parameters must remain unchanged.".into());
    }

    let source = read_corpus_source(regression_corpus)?;
    if source.truncated {
        return Err("The regression corpus reached a read limit; Auto-Learn requires a complete, bounded holdout.".into());
    }
    let (baseline_loss, baseline_accuracy_percent, baseline_examples) =
        evaluate_auto_learn_regression_tail(&source.bytes, baseline)?;
    let (candidate_loss, candidate_accuracy_percent, candidate_examples) =
        evaluate_auto_learn_regression_tail(&source.bytes, candidate)?;
    if baseline_examples != candidate_examples {
        return Err("Baseline and candidate did not evaluate the same regression examples.".into());
    }
    let accepted = auto_learn_quality_guard(
        baseline_loss,
        baseline_accuracy_percent,
        candidate_loss,
        candidate_accuracy_percent,
    );
    let reason = if accepted {
        "Candidate passed the held-out no-regression guard (loss and accuracy are no worse)."
            .to_string()
    } else {
        "Candidate was rejected because held-out loss or next-character accuracy regressed."
            .to_string()
    };
    Ok(AutoLearnQualityReport {
        baseline_seed: baseline.seed,
        candidate_seed: candidate.seed,
        examples: baseline_examples,
        baseline_loss,
        candidate_loss,
        baseline_accuracy_percent,
        candidate_accuracy_percent,
        accepted,
        reason,
    })
}

fn evaluate_auto_learn_regression_tail(
    corpus_snapshot: &[u8],
    model: &SeededContextModel,
) -> Result<(f32, f32, usize), String> {
    let source = normalize_seed_search_corpus(
        &corpus_snapshot[..corpus_snapshot.len().min(MAX_CORPUS_BYTES)],
    );
    let characters = source.chars().collect::<Vec<_>>();
    if characters.len() < 80 {
        return Err("Held-out regression corpus needs at least 80 characters.".into());
    }
    let (_, test_start) = split_boundaries(characters.len(), SplitPlan::SeedSearchThreeWay);
    let vocabulary = vocabulary_from_model(model);
    let token_ids = characters
        .iter()
        .map(|character| {
            vocabulary
                .id_by_character
                .get(character)
                .copied()
                .unwrap_or(0)
        })
        .collect::<Vec<_>>();
    let (loss, accuracy, count) = if model.recurrent.is_some() {
        let examples = sample_recurrent_examples(
            &token_ids,
            test_start,
            token_ids.len(),
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        );
        let examples = evenly_sample(examples, MAX_AUTO_LEARN_REGRESSION_EXAMPLES);
        let (loss, accuracy) = evaluate_recurrent(model, &examples);
        (loss, accuracy, examples.len())
    } else {
        let examples = sample_context_examples(
            &token_ids,
            test_start,
            token_ids.len(),
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        );
        let examples = evenly_sample(examples, MAX_AUTO_LEARN_REGRESSION_EXAMPLES);
        let (loss, accuracy) = evaluate(model, &examples);
        (loss, accuracy, examples.len())
    };
    if count < MIN_AUTO_LEARN_REGRESSION_EXAMPLES {
        return Err(format!(
            "Held-out regression tail has {count} examples; at least {MIN_AUTO_LEARN_REGRESSION_EXAMPLES} are required."
        ));
    }
    if !loss.is_finite() || !accuracy.is_finite() {
        return Err(
            "Regression evaluation returned a non-finite metric; candidate was not adopted.".into(),
        );
    }
    Ok((loss, accuracy, count))
}

fn evenly_sample<T>(examples: Vec<T>, maximum: usize) -> Vec<T> {
    if maximum == 0 {
        return Vec::new();
    }
    if examples.len() <= maximum {
        return examples;
    }
    if maximum == 1 {
        return examples.into_iter().take(1).collect();
    }
    let last = examples.len() - 1;
    let denominator = maximum - 1;
    let mut source = examples.into_iter();
    let mut selected = Vec::with_capacity(maximum);
    let mut next_index = 0_usize;
    for target in 0..maximum {
        let wanted = target * last / denominator;
        while next_index < wanted {
            let _ = source.next();
            next_index += 1;
        }
        selected.push(source.next().expect("selected index is within the source"));
        next_index += 1;
    }
    selected
}

fn auto_learn_quality_guard(
    baseline_loss: f32,
    baseline_accuracy_percent: f32,
    candidate_loss: f32,
    candidate_accuracy_percent: f32,
) -> bool {
    const LOSS_EPSILON: f32 = 1e-6;
    const ACCURACY_EPSILON_PERCENT: f32 = 1e-4;
    baseline_loss.is_finite()
        && baseline_accuracy_percent.is_finite()
        && candidate_loss.is_finite()
        && candidate_accuracy_percent.is_finite()
        && candidate_loss <= baseline_loss + LOSS_EPSILON
        && candidate_accuracy_percent + ACCURACY_EPSILON_PERCENT >= baseline_accuracy_percent
}

fn project_seed_logits(logits: &[f32], direction: &[f32], perturbation: f32) -> u64 {
    logits
        .iter()
        .zip(direction)
        .enumerate()
        .fold(0_u64, |seed, (bit, (logit, direction))| {
            if logit + perturbation * direction >= 0.0 {
                seed | (1_u64 << bit)
            } else {
                seed
            }
        })
}

fn mutate_seed_bits(seed: u64, rng: &mut SplitMix64) -> u64 {
    let mut candidate = seed;
    let bit_flips = 1 + rng.index(4);
    for _ in 0..bit_flips {
        candidate ^= 1_u64 << rng.index(u64::BITS as usize);
    }
    if candidate == seed {
        candidate ^= 1;
    }
    candidate
}

fn mutate_model_seed(model: &SeededContextModel, rng: &mut SplitMix64) -> SeededContextModel {
    SeededContextModel {
        seed: mutate_seed_bits(model.seed, rng),
        ..model.clone()
    }
}

/// Continue stateless-SGD training from an existing model, preserving its seed, vocabulary,
/// context configuration, and learned parameters.
#[cfg(test)]
pub fn continue_training_from_model(
    path: &Path,
    model: SeededContextModel,
    epochs: usize,
    learning_rate: f32,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    validate_model(&model)?;
    train_corpus_file_inner(
        TrainingRequest {
            path,
            corpus_snapshot: None,
            epochs,
            seed: model.seed,
            learning_rate,
            context_length: model.context_length,
            split_plan: SplitPlan::StandardTrainValidation,
            initial_model: Some(model),
            cancellation: None,
        },
        progress,
    )
}

/// Continue training an existing model with cooperative cancellation between complete epochs.
pub fn continue_training_from_model_cancellable(
    path: &Path,
    model: SeededContextModel,
    epochs: usize,
    learning_rate: f32,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    validate_model(&model)?;
    train_corpus_file_inner(
        TrainingRequest {
            path,
            corpus_snapshot: None,
            epochs,
            seed: model.seed,
            learning_rate,
            context_length: model.context_length,
            split_plan: SplitPlan::StandardTrainValidation,
            initial_model: Some(model),
            cancellation: Some(cancellation),
        },
        progress,
    )
}

struct TrainingRequest<'a> {
    path: &'a Path,
    corpus_snapshot: Option<&'a [u8]>,
    epochs: usize,
    seed: u64,
    learning_rate: f32,
    context_length: usize,
    split_plan: SplitPlan,
    initial_model: Option<SeededContextModel>,
    cancellation: Option<&'a AtomicBool>,
}

struct WarmupEvaluation<'a> {
    report: &'a TrainingReport,
    test: SeedOptimizerTestCandidate,
    test_examples: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitPlan {
    StandardTrainValidation,
    SeedSearchThreeWay,
    SeedSearchThreeWayRecurrent,
}

#[derive(Clone, Copy)]
struct CorpusFitConfig {
    seed: u64,
    epochs: usize,
    learning_rate: f32,
    context_length: usize,
}

fn train_corpus_snapshot_cancellable(
    path: &Path,
    corpus_snapshot: &[u8],
    config: CorpusFitConfig,
    cancellation: &AtomicBool,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    let CorpusFitConfig {
        seed,
        epochs,
        learning_rate,
        context_length,
    } = config;
    train_corpus_file_inner(
        TrainingRequest {
            path,
            corpus_snapshot: Some(corpus_snapshot),
            epochs,
            seed,
            learning_rate,
            context_length,
            split_plan: SplitPlan::SeedSearchThreeWay,
            initial_model: None,
            cancellation: Some(cancellation),
        },
        progress,
    )
}

const IGNORED_CORPUS_DIRS: &[&str] = &[
    ".git",
    ".localloop",
    ".next",
    ".nuxt",
    ".venv",
    ".cache",
    "__pycache__",
    "build",
    "coverage",
    "dist",
    "node_modules",
    "target",
    "vendor",
    "venv",
];

pub fn read_corpus_source(path: &Path) -> Result<CorpusSource, String> {
    let metadata =
        fs::metadata(path).map_err(|error| format!("Could not inspect corpus source: {error}"))?;
    if metadata.is_file() {
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|error| format!("Could not open corpus file: {error}"))?
            .take((MAX_CORPUS_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("Could not read corpus file: {error}"))?;
        let truncated = bytes.len() > MAX_CORPUS_BYTES;
        bytes.truncate(MAX_CORPUS_BYTES);
        return Ok(CorpusSource {
            bytes,
            files_read: 1,
            directories_scanned: 0,
            truncated,
        });
    }
    if !metadata.is_dir() {
        return Err("Corpus source must be a regular text file or a folder.".to_string());
    }

    let root =
        fs::canonicalize(path).map_err(|error| format!("Could not open corpus folder: {error}"))?;
    let mut pending = vec![(root.clone(), 0_usize)];
    let mut files = Vec::<PathBuf>::new();
    let mut directories_scanned = 0_usize;
    let mut truncated = false;
    let mut file_limit_reached = false;

    while let Some((directory, depth)) = pending.pop() {
        if directories_scanned >= MAX_CORPUS_DIRECTORIES {
            truncated = true;
            break;
        }
        directories_scanned += 1;
        let directory_entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(_) => {
                truncated = true;
                continue;
            }
        };
        let (entries, entries_truncated) = bounded_sorted_directory_entries(directory_entries);
        truncated |= entries_truncated;
        if entries.is_empty() && entries_truncated {
            continue;
        }

        for entry in entries {
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => {
                    truncated = true;
                    continue;
                }
            };
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if IGNORED_CORPUS_DIRS.contains(&name.as_ref()) {
                    continue;
                }
                if depth < MAX_CORPUS_DEPTH {
                    if pending.len() < MAX_CORPUS_DIRECTORIES {
                        pending.push((entry.path(), depth + 1));
                    } else {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
                continue;
            }
            if file_type.is_file() && is_corpus_text_candidate(&entry.path()) {
                files.push(entry.path());
                if files.len() > MAX_CORPUS_FILES {
                    files.pop();
                    truncated = true;
                    file_limit_reached = true;
                    break;
                }
            }
        }
        if file_limit_reached {
            break;
        }
    }

    files.sort();
    let mut bytes = Vec::new();
    let mut files_read = 0_usize;
    for (index, file_path) in files.iter().enumerate() {
        if bytes.len() >= MAX_CORPUS_BYTES {
            truncated = true;
            break;
        }
        if files_read > 0 {
            bytes.push(b'\n');
        }
        let remaining = MAX_CORPUS_BYTES.saturating_sub(bytes.len());
        let canonical_file = match fs::canonicalize(file_path) {
            Ok(path) if path.starts_with(&root) => path,
            _ => {
                truncated = true;
                continue;
            }
        };
        if !fs::metadata(&canonical_file).is_ok_and(|metadata| metadata.is_file()) {
            truncated = true;
            continue;
        }
        let mut content = Vec::new();
        if File::open(&canonical_file)
            .and_then(|file| file.take((remaining + 1) as u64).read_to_end(&mut content))
            .is_err()
        {
            truncated = true;
            continue;
        }
        files_read += 1;
        if content.len() > remaining {
            content.truncate(remaining);
            truncated = true;
        }
        bytes.extend_from_slice(&content);
        if bytes.len() >= MAX_CORPUS_BYTES {
            if index + 1 < files.len() {
                truncated = true;
            }
            break;
        }
    }

    Ok(CorpusSource {
        bytes,
        files_read,
        directories_scanned,
        truncated,
    })
}

fn bounded_sorted_directory_entries(
    directory_entries: impl IntoIterator<Item = std::io::Result<fs::DirEntry>>,
) -> (Vec<fs::DirEntry>, bool) {
    let mut entries = Vec::new();
    let mut truncated = false;
    let mut scanned = 0_usize;
    for entry in directory_entries {
        scanned += 1;
        if scanned > MAX_CORPUS_DIRECTORY_SCAN_ENTRIES {
            return (Vec::new(), true);
        }
        match entry {
            Ok(entry) => entries.push(entry),
            Err(_) => truncated = true,
        }
    }
    entries.sort_by_key(|entry| entry.file_name());
    if entries.len() > MAX_CORPUS_ENTRIES_PER_DIRECTORY {
        entries.truncate(MAX_CORPUS_ENTRIES_PER_DIRECTORY);
        truncated = true;
    }
    (entries, truncated)
}

/// Validate editor or manifest examples against the same bounded text and pair-count limits.
pub fn validate_paired_media_manifest_entries(
    entries: &[PairedMediaManifestEntry],
) -> Result<(), String> {
    if entries.is_empty() {
        return Err("Paired-media dataset contains no examples.".into());
    }
    if entries.len() > MAX_MEDIA_TEXT_PAIRS {
        return Err(format!(
            "Paired-media dataset exceeds the {MAX_MEDIA_TEXT_PAIRS}-pair limit."
        ));
    }
    let mut total_target_characters = 0_usize;
    for (index, entry) in entries.iter().enumerate() {
        let pair_number = index + 1;
        if entry.media_paths.is_empty() || entry.media_paths.len() > MAX_MEDIA_PARTS_PER_EXAMPLE {
            return Err(format!(
                "Pair {pair_number} must contain 1–{MAX_MEDIA_PARTS_PER_EXAMPLE} ordered media parts."
            ));
        }
        if entry.prompt.chars().count() > MAX_MEDIA_PAIR_PROMPT_CHARS {
            return Err(format!(
                "Pair {pair_number} prompt exceeds the {MAX_MEDIA_PAIR_PROMPT_CHARS}-character limit."
            ));
        }
        if entry.target.trim().is_empty()
            || entry.target.chars().count() > MAX_MEDIA_PAIR_TARGET_CHARS
        {
            return Err(format!(
                "Pair {pair_number} target must contain 1–{MAX_MEDIA_PAIR_TARGET_CHARS} characters."
            ));
        }
        total_target_characters = total_target_characters
            .checked_add(entry.target.chars().flat_map(char::to_lowercase).count())
            .ok_or_else(|| "Paired-media target size overflowed its safety bound.".to_string())?;
        if total_target_characters > MAX_MEDIA_PAIR_TOTAL_TARGET_CHARS {
            return Err(format!(
                "Paired-media targets exceed the {MAX_MEDIA_PAIR_TOTAL_TARGET_CHARS}-character total limit."
            ));
        }
    }
    Ok(())
}

fn canonical_media_root(root: &Path) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|error| format!("Could not resolve paired-media dataset folder: {error}"))?;
    if !fs::metadata(&root).is_ok_and(|metadata| metadata.is_dir()) {
        return Err("Paired-media dataset folder must be a local directory.".into());
    }
    Ok(root)
}

fn confined_media_path(path: &Path, root: &Path, pair_number: usize) -> Result<PathBuf, String> {
    let path = path
        .canonicalize()
        .map_err(|error| format!("Pair {pair_number} media file could not be resolved: {error}"))?;
    if !path.starts_with(root) || !fs::metadata(&path).is_ok_and(|metadata| metadata.is_file()) {
        return Err(format!(
            "Pair {pair_number} media path must resolve to a regular file inside the manifest directory."
        ));
    }
    Ok(path)
}
fn confined_relative_media_path(
    value: &str,
    root: &Path,
    pair_number: usize,
    part_number: usize,
) -> Result<PathBuf, String> {
    let relative_path = Path::new(value);
    if relative_path.is_absolute()
        || relative_path.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(format!(
            "Pair {pair_number} media part {part_number} path must stay relative to the manifest directory."
        ));
    }
    let path = root.join(relative_path).canonicalize().map_err(|error| {
        format!("Pair {pair_number} media part {part_number} could not be resolved: {error}")
    })?;
    if !path.starts_with(root) || !fs::metadata(&path).is_ok_and(|metadata| metadata.is_file()) {
        return Err(format!(
            "Pair {pair_number} media part {part_number} must resolve to a regular file inside the manifest directory."
        ));
    }
    Ok(path)
}

/// Decode one selected editor item with the established bounded decoder/projector before it is
/// admitted to the visible dataset. Training reprojects it with the active checkpoint's seed.
pub fn validate_paired_media_draft_entry(
    mut entry: PairedMediaManifestEntry,
    root: &Path,
) -> Result<PairedMediaManifestEntry, String> {
    let root = canonical_media_root(root)?;
    validate_paired_media_manifest_entries(std::slice::from_ref(&entry))?;
    for path in &mut entry.media_paths {
        *path = confined_media_path(path, &root, 1)?;
    }
    project_local_media_parts(&entry.media_paths, 0, 8)
        .map_err(|error| format!("Selected media parts could not be combined: {error}"))?;
    Ok(entry)
}
/// Read and validate a bounded JSONL manifest without decoding its media. The caller must still
/// use `load_paired_media_manifest` or the paired trainer to invoke the bounded decoders.
pub fn read_paired_media_manifest_entries(
    manifest_path: &Path,
) -> Result<Vec<PairedMediaManifestEntry>, String> {
    let manifest_path = manifest_path
        .canonicalize()
        .map_err(|error| format!("Could not resolve paired-media manifest: {error}"))?;
    let metadata = fs::metadata(&manifest_path)
        .map_err(|error| format!("Could not inspect paired-media manifest: {error}"))?;
    if !metadata.is_file() {
        return Err("Paired-media manifest must be one local regular JSONL file.".into());
    }
    if metadata.len() > MAX_MEDIA_PAIR_MANIFEST_BYTES as u64 {
        return Err("Paired-media manifest exceeds the 1 MiB safety limit.".into());
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    File::open(&manifest_path)
        .map_err(|error| format!("Could not open paired-media manifest: {error}"))?
        .take((MAX_MEDIA_PAIR_MANIFEST_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read paired-media manifest: {error}"))?;
    if bytes.len() > MAX_MEDIA_PAIR_MANIFEST_BYTES {
        return Err("Paired-media manifest exceeds the 1 MiB safety limit.".into());
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| format!("Paired-media manifest is not UTF-8 JSONL: {error}"))?;
    let root = manifest_path
        .parent()
        .ok_or_else(|| "Paired-media manifest has no containing directory.".to_string())?;
    let mut entries = Vec::new();

    for (line_index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        if entries.len() >= MAX_MEDIA_TEXT_PAIRS {
            return Err(format!(
                "Paired-media manifest exceeds the {MAX_MEDIA_TEXT_PAIRS}-pair limit."
            ));
        }
        let pair_number = line_index + 1;
        let value: Value = serde_json::from_str(line).map_err(|error| {
            format!("Paired-media manifest line {pair_number} is not valid JSON: {error}")
        })?;
        let media_values = if let Some(parts) = value.get("media_parts") {
            let parts = parts.as_array().ok_or_else(|| {
                format!("Pair {pair_number} 'media_parts' must be an ordered array of paths.")
            })?;
            if parts.len() > MAX_MEDIA_PARTS_PER_EXAMPLE {
                return Err(format!(
                    "Pair {pair_number} exceeds the {MAX_MEDIA_PARTS_PER_EXAMPLE}-part limit."
                ));
            }
            parts
                .iter()
                .enumerate()
                .map(|(part_index, part)| {
                    part.as_str().ok_or_else(|| {
                        format!(
                            "Pair {pair_number} media part {} must be a relative path string.",
                            part_index + 1
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?
        } else if let Some(media_value) = value.get("media").and_then(Value::as_str) {
            vec![media_value]
        } else {
            return Err(format!(
                "Pair {pair_number} must include a legacy 'media' path or ordered 'media_parts' array."
            ));
        };
        let prompt = value
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Pair {pair_number} must include a text 'prompt' field."))?;
        let target = value
            .get("target")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Pair {pair_number} must include a text 'target' field."))?;
        let media_paths = media_values
            .into_iter()
            .enumerate()
            .map(|(part_index, media_value)| {
                confined_relative_media_path(media_value, root, pair_number, part_index + 1)
            })
            .collect::<Result<Vec<_>, _>>()?;
        entries.push(PairedMediaManifestEntry {
            media_paths,
            prompt: prompt.to_string(),
            target: target.to_string(),
        });
    }
    validate_paired_media_manifest_entries(&entries)?;
    Ok(entries)
}

/// Write the editor dataset in the compatible JSONL format. Media files remain in place and must
/// be inside the manifest folder; paths are serialized relative to that folder.
pub fn save_paired_media_manifest(
    manifest_path: &Path,
    entries: &[PairedMediaManifestEntry],
) -> Result<(), String> {
    validate_paired_media_manifest_entries(entries)?;
    let parent = manifest_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let root = canonical_media_root(parent)?;
    if let Some(file_name) = manifest_path.file_name() {
        let destination = root.join(file_name);
        if destination.exists() {
            let existing = destination
                .canonicalize()
                .map_err(|error| format!("Could not resolve paired-media manifest: {error}"))?;
            if existing.parent() != Some(root.as_path())
                || !fs::metadata(&existing).is_ok_and(|metadata| metadata.is_file())
            {
                return Err("Paired-media manifest destination must be a regular file in the dataset folder.".into());
            }
        }
        let mut contents = String::new();
        for (index, entry) in entries.iter().enumerate() {
            let relative_paths = entry
                .media_paths
                .iter()
                .enumerate()
                .map(|(part_index, media_path)| {
                    let media_path = confined_media_path(media_path, &root, index + 1)
                        .map_err(|error| {
                            format!(
                                "Pair {} media part {}: {error}",
                                index + 1,
                                part_index + 1
                            )
                        })?;
                    let relative = media_path.strip_prefix(&root).map_err(|_| {
                        format!(
                            "Pair {} media part {} path must stay relative to the manifest directory.",
                            index + 1,
                            part_index + 1
                        )
                    })?;
                    Ok(relative.to_string_lossy().into_owned())
                })
                .collect::<Result<Vec<_>, String>>()?;
            let value = json!({
                "media_parts": relative_paths,
                "prompt": entry.prompt,
                "target": entry.target,
            });
            contents.push_str(&value.to_string());
            contents.push('\n');
        }
        if contents.len() > MAX_MEDIA_PAIR_MANIFEST_BYTES {
            return Err("Paired-media manifest exceeds the 1 MiB safety limit.".into());
        }
        fs::write(destination, contents)
            .map_err(|error| format!("Could not save paired-media manifest: {error}"))
    } else {
        Err("Choose a filename for the paired-media manifest.".into())
    }
}

fn project_paired_media_entries(
    entries: &[PairedMediaManifestEntry],
    root: &Path,
    seed: u64,
    embedding_dim: usize,
) -> Result<Vec<PairedMediaExample>, String> {
    validate_paired_media_manifest_entries(entries)?;
    let root = canonical_media_root(root)?;
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let pair_number = index + 1;
            let media_paths = entry
                .media_paths
                .iter()
                .enumerate()
                .map(|(part_index, path)| {
                    confined_media_path(path, &root, pair_number).map_err(|error| {
                        format!("Pair {pair_number} media part {}: {error}", part_index + 1)
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let projected_media = project_local_media_parts(&media_paths, seed, embedding_dim)
                .map_err(|error| {
                    format!(
                        "Pair {pair_number} media parts could not be decoded/projected: {error}"
                    )
                })?;
            if projected_media.is_empty() {
                return Err(format!(
                    "Pair {pair_number} media produced no conditioning tokens."
                ));
            }
            Ok(PairedMediaExample {
                media_paths,
                prompt: entry.prompt.clone(),
                target: entry.target.clone(),
                projected_media,
            })
        })
        .collect()
}

/// Read a bounded JSONL manifest and project every referenced file through the established
/// seed-derived image/audio/video conditioners.
pub fn load_paired_media_manifest(
    manifest_path: &Path,
    seed: u64,
    embedding_dim: usize,
) -> Result<Vec<PairedMediaExample>, String> {
    let entries = read_paired_media_manifest_entries(manifest_path)?;
    let manifest_path = manifest_path
        .canonicalize()
        .map_err(|error| format!("Could not resolve paired-media manifest: {error}"))?;
    let root = manifest_path
        .parent()
        .ok_or_else(|| "Paired-media manifest has no containing directory.".to_string())?;
    project_paired_media_entries(&entries, root, seed, embedding_dim)
}

/// Continue a recurrent checkpoint with causal character targets conditioned on each paired
/// local media item. The projection is fixed by the model seed; all updates use the normal
/// recurrent/readout BPTT path with non-empty media vectors, never a text-only fallback.
pub fn train_paired_media_text_cancellable(
    model: SeededContextModel,
    manifest_path: &Path,
    epochs: usize,
    learning_rate: f32,
    cancellation: &AtomicBool,
    progress: impl FnMut(PairedMediaProgress),
) -> Result<PairedMediaTrainingReport, String> {
    validate_model(&model)?;
    let embedding_dim = model
        .recurrent
        .as_ref()
        .map(|mixer| mixer.embedding_dim)
        .ok_or_else(|| {
            "Paired-media training requires a recurrent checkpoint; no text-only fallback is used."
                .to_string()
        })?;
    if !(1..=40).contains(&epochs) {
        return Err("Paired-media training epochs must be between 1 and 40.".into());
    }
    if !learning_rate.is_finite() || !(0.001..=0.5).contains(&learning_rate) {
        return Err("Paired-media learning rate must be finite and between 0.001 and 0.5.".into());
    }
    let pairs = load_paired_media_manifest(manifest_path, model.seed, embedding_dim)?;
    train_paired_media_examples_cancellable(
        model,
        pairs,
        epochs,
        learning_rate,
        cancellation,
        progress,
    )
}

/// Train GUI-edited pairs without requiring a hand-authored or temporary manifest. The dataset
/// still uses identical path confinement, media decoding/projectors, bounds, and recurrent updates.
pub fn train_paired_media_entries_cancellable(
    model: SeededContextModel,
    entries: &[PairedMediaManifestEntry],
    root: &Path,
    epochs: usize,
    learning_rate: f32,
    cancellation: &AtomicBool,
    progress: impl FnMut(PairedMediaProgress),
) -> Result<PairedMediaTrainingReport, String> {
    validate_model(&model)?;
    if model.tokenizer.is_some() {
        return Err(
            "Paired-media fine-tuning currently supports character-level target labels only."
                .into(),
        );
    }
    let embedding_dim = model
        .recurrent
        .as_ref()
        .map(|mixer| mixer.embedding_dim)
        .ok_or_else(|| {
            "Paired-media training requires a recurrent checkpoint; no text-only fallback is used."
                .to_string()
        })?;
    if !(1..=40).contains(&epochs) {
        return Err("Paired-media training epochs must be between 1 and 40.".into());
    }
    if !learning_rate.is_finite() || !(0.001..=0.5).contains(&learning_rate) {
        return Err("Paired-media learning rate must be finite and between 0.001 and 0.5.".into());
    }
    let pairs = project_paired_media_entries(entries, root, model.seed, embedding_dim)?;
    train_paired_media_examples_cancellable(
        model,
        pairs,
        epochs,
        learning_rate,
        cancellation,
        progress,
    )
}

fn train_paired_media_examples_cancellable(
    mut model: SeededContextModel,
    pairs: Vec<PairedMediaExample>,
    epochs: usize,
    learning_rate: f32,
    cancellation: &AtomicBool,
    mut progress: impl FnMut(PairedMediaProgress),
) -> Result<PairedMediaTrainingReport, String> {
    validate_model(&model)?;
    if model.tokenizer.is_some() {
        return Err(
            "Paired-media fine-tuning currently supports character-level target labels only."
                .into(),
        );
    }
    if model.recurrent.is_none() {
        return Err(
            "Paired-media training requires a recurrent checkpoint; no text-only fallback is used."
                .into(),
        );
    }
    if !(1..=40).contains(&epochs) {
        return Err("Paired-media training epochs must be between 1 and 40.".into());
    }
    if !learning_rate.is_finite() || !(0.001..=0.5).contains(&learning_rate) {
        return Err("Paired-media learning rate must be finite and between 0.001 and 0.5.".into());
    }
    let embedding_dim = model.recurrent.as_ref().unwrap().embedding_dim;
    model.media_projectors.get_or_insert_with(|| {
        TrainableMediaProjectors::identity(model.recurrent.as_ref().unwrap().embedding_dim)
    });
    let target_ids = pairs
        .iter()
        .map(|pair| target_character_ids(&model, &pair.target))
        .collect::<Vec<_>>();
    let target_characters = target_ids.iter().map(Vec::len).sum::<usize>();
    if target_characters == 0 {
        return Err("Paired-media targets contain no trainable characters.".into());
    }
    let initial_loss = evaluate_paired_media_loss(&model, &pairs, &target_ids);
    let started = Instant::now();
    let mut epochs_completed = 0;
    let mut cancelled = false;

    for epoch in 0..epochs {
        if cancellation.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        for (pair, targets) in pairs.iter().zip(&target_ids) {
            let projected_media = &pair.projected_media;
            let mut context_ids = context_ids_from_text(&model, &pair.prompt);
            for target in targets {
                let example = paired_recurrent_example(&model, &context_ids, *target);
                train_recurrent_one_on_media(
                    &mut model,
                    &example,
                    projected_media,
                    embedding_dim,
                    learning_rate,
                )?;
                context_ids.push(*target);
                if context_ids.len() > model.context_length {
                    context_ids.remove(0);
                }
            }
        }
        epochs_completed += 1;
        let loss = evaluate_paired_media_loss(&model, &pairs, &target_ids);
        progress(PairedMediaProgress {
            epoch: epoch + 1,
            epochs,
            target_updates: epochs_completed * target_characters,
            loss,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    cancelled |= cancellation.load(Ordering::Relaxed) && epochs_completed < epochs;
    let final_loss = evaluate_paired_media_loss(&model, &pairs, &target_ids);
    Ok(PairedMediaTrainingReport {
        model,
        pairs: pairs.len(),
        target_characters,
        epochs_completed,
        cancelled,
        initial_loss,
        final_loss,
    })
}

fn target_character_ids(model: &SeededContextModel, target: &str) -> Vec<usize> {
    target
        .chars()
        .flat_map(char::to_lowercase)
        .map(|character| {
            model
                .vocabulary
                .iter()
                .position(|token| token == &character.to_string())
                .unwrap_or(0)
        })
        .collect()
}

fn paired_recurrent_example(
    model: &SeededContextModel,
    context_ids: &[usize],
    target: usize,
) -> RecurrentExample {
    RecurrentExample {
        context_ids: context_ids.to_vec(),
        context_bucket: context_bucket(
            context_ids,
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        ),
        target,
    }
}

fn train_recurrent_one_on_media(
    model: &mut SeededContextModel,
    example: &RecurrentExample,
    projected_media: &ProjectedMultimodalInput,
    embedding_dim: usize,
    learning_rate: f32,
) -> Result<(), String> {
    if model
        .recurrent
        .as_ref()
        .is_none_or(|mixer| mixer.embedding_dim != embedding_dim)
        || projected_media.embedding_dim != embedding_dim
        || projected_media.tokens.is_empty()
        || projected_media.tokens.len() > MAX_MULTIMODAL_TOKENS
        || projected_media.tokens.iter().any(|token| {
            token.embedding.len() != embedding_dim
                || token.embedding.iter().any(|value| !value.is_finite())
        })
    {
        return Err("Paired-media update requires valid non-empty projected media matching the recurrent width.".into());
    }
    if model.ttt_e2e {
        train_recurrent_ttt_episode(model, example, learning_rate, Some(projected_media));
    } else {
        train_recurrent_one_raw(model, example, learning_rate, Some(projected_media));
    }
    Ok(())
}

fn evaluate_paired_media_loss(
    model: &SeededContextModel,
    pairs: &[PairedMediaExample],
    target_ids: &[Vec<usize>],
) -> f32 {
    let mut loss = 0.0;
    let mut count = 0;
    for (pair, targets) in pairs.iter().zip(target_ids) {
        let mut context_ids = context_ids_from_text(model, &pair.prompt);
        for target in targets {
            let example = paired_recurrent_example(model, &context_ids, *target);
            loss += recurrent_cross_entropy_loss(model, &example, Some(&pair.projected_media));
            count += 1;
            context_ids.push(*target);
            if context_ids.len() > model.context_length {
                context_ids.remove(0);
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        loss / count as f32
    }
}

fn is_corpus_text_candidate(path: &Path) -> bool {
    let basename = path
        .file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(
        basename.as_str(),
        "readme" | "license" | "makefile" | "dockerfile" | "cmakelists.txt"
    ) {
        return true;
    }
    let Some(extension) = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
    else {
        return false;
    };
    matches!(
        extension.as_str(),
        "rs" | "py"
            | "pyi"
            | "js"
            | "jsx"
            | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "mts"
            | "cts"
            | "go"
            | "java"
            | "kt"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "cs"
            | "php"
            | "rb"
            | "lua"
            | "sh"
            | "sql"
            | "md"
            | "mdx"
            | "txt"
            | "rst"
            | "adoc"
            | "toml"
            | "json"
            | "jsonc"
            | "yaml"
            | "yml"
            | "html"
            | "css"
            | "scss"
            | "xml"
            | "proto"
            | "graphql"
            | "vue"
            | "svelte"
    )
}

fn split_boundaries(character_count: usize, plan: SplitPlan) -> (usize, usize) {
    match plan {
        SplitPlan::StandardTrainValidation => (
            (character_count * 4 / 5).clamp(2, character_count - 2),
            character_count,
        ),
        SplitPlan::SeedSearchThreeWay | SplitPlan::SeedSearchThreeWayRecurrent => {
            let training_end = (character_count * 7 / 10).clamp(2, character_count - 2);
            let validation_end =
                (character_count * 85 / 100).clamp(training_end + 1, character_count - 1);
            (training_end, validation_end)
        }
    }
}

fn normalize_seed_search_corpus(bytes: &[u8]) -> String {
    // Character-local folding prevents context-sensitive casing from crossing split boundaries.
    String::from_utf8_lossy(bytes)
        .chars()
        .flat_map(|character| character.to_lowercase())
        .collect()
}

fn train_corpus_file_inner(
    request: TrainingRequest<'_>,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    train_corpus_file_inner_with_architecture(
        request,
        RecurrentArchitectureConfig::default(),
        progress,
    )
}

fn train_corpus_file_inner_with_architecture(
    request: TrainingRequest<'_>,
    recurrent_architecture: RecurrentArchitectureConfig,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    train_corpus_file_inner_with_composition(request, recurrent_architecture.into(), progress)
}

fn train_corpus_file_inner_with_composition(
    request: TrainingRequest<'_>,
    recurrent_architecture: RecurrentCompositionConfig,
    progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    train_corpus_file_inner_with_composition_and_projection_mode(
        request,
        recurrent_architecture,
        TanhRnnProjectionMode::Dense,
        progress,
    )
}

fn train_corpus_file_inner_with_composition_and_projection_mode(
    request: TrainingRequest<'_>,
    recurrent_architecture: RecurrentCompositionConfig,
    projection_mode: TanhRnnProjectionMode,
    mut progress: impl FnMut(TrainingProgress),
) -> Result<TrainingReport, String> {
    let TrainingRequest {
        path,
        corpus_snapshot,
        epochs,
        seed,
        learning_rate,
        context_length,
        split_plan,
        initial_model,
        cancellation,
    } = request;
    if initial_model
        .as_ref()
        .is_some_and(|model| model.tokenizer.is_some())
    {
        return Err(
            "This is a BPE token checkpoint; use continue_tokenized_training_from_model_cancellable."
                .into(),
        );
    }
    let continued_from_existing_model = initial_model.is_some();
    let recurrent_mode = split_plan == SplitPlan::SeedSearchThreeWayRecurrent
        || initial_model
            .as_ref()
            .is_some_and(|model| model.recurrent.is_some());
    if recurrent_mode && initial_model.is_none() {
        recurrent_architecture.validate()?;
        validate_tanh_rnn_projection_mode(projection_mode, &recurrent_architecture)?;
    }
    if !(1..=40).contains(&epochs) {
        return Err("Training epochs must be between 1 and 40.".to_string());
    }
    if !learning_rate.is_finite() || !(0.001..=1.0).contains(&learning_rate) {
        return Err("Learning rate must be finite and between 0.001 and 1.0.".to_string());
    }
    if !(1..=MAX_CONTEXT_LENGTH).contains(&context_length) {
        return Err(format!(
            "Character context length must be between 1 and {MAX_CONTEXT_LENGTH}."
        ));
    }

    let corpus_source = match corpus_snapshot {
        Some(snapshot) => CorpusSource {
            bytes: snapshot.to_vec(),
            files_read: 0,
            directories_scanned: 0,
            truncated: snapshot.len() > MAX_CORPUS_BYTES,
        },
        None => read_corpus_source(path)?,
    };
    let source_truncated = corpus_source.truncated || corpus_source.bytes.len() > MAX_CORPUS_BYTES;
    let source_files_read = corpus_source.files_read;
    let mut bytes = corpus_source.bytes;
    bytes.truncate(MAX_CORPUS_BYTES);
    let source_bytes_read = bytes.len();
    let source = match split_plan {
        SplitPlan::StandardTrainValidation => String::from_utf8_lossy(&bytes).to_lowercase(),
        SplitPlan::SeedSearchThreeWay | SplitPlan::SeedSearchThreeWayRecurrent => {
            normalize_seed_search_corpus(&bytes)
        }
    };
    let characters = source.chars().collect::<Vec<_>>();
    if characters.len() < 80 {
        return Err(
            "Corpus needs at least 80 characters for a useful train/validation split.".to_string(),
        );
    }

    let (training_end, validation_end) = split_boundaries(characters.len(), split_plan);
    let vocabulary = initial_model
        .as_ref()
        .map(vocabulary_from_model)
        .unwrap_or_else(|| build_vocabulary(&characters[..training_end]));
    let token_ids = characters
        .iter()
        .map(|character| {
            vocabulary
                .id_by_character
                .get(character)
                .copied()
                .unwrap_or(0)
        })
        .collect::<Vec<_>>();
    let vocabulary_size = vocabulary.names.len();
    let context_buckets = initial_model
        .as_ref()
        .map_or(CONTEXT_BUCKET_COUNT, |model| model.context_buckets);
    let training = sample_context_examples(
        &token_ids,
        1,
        training_end,
        context_length,
        context_buckets,
        vocabulary_size,
    );
    let validation = sample_context_examples(
        &token_ids,
        training_end,
        validation_end,
        context_length,
        context_buckets,
        vocabulary_size,
    );
    let recurrent_training = recurrent_mode.then(|| {
        sample_recurrent_examples(
            &token_ids,
            1,
            training_end,
            context_length,
            context_buckets,
            vocabulary_size,
        )
    });
    let recurrent_validation = recurrent_mode.then(|| {
        sample_recurrent_examples(
            &token_ids,
            training_end,
            validation_end,
            context_length,
            context_buckets,
            vocabulary_size,
        )
    });
    if training.len() < 2 || validation.is_empty() {
        return Err(
            "Could not form non-empty training and selection-validation examples.".to_string(),
        );
    }

    let new_rank = if recurrent_mode {
        recurrent_architecture.readout_rank
    } else {
        BASIS_RANK
    };
    let mut model = match initial_model {
        Some(model) => model,
        None => SeededContextModel {
            seed,
            rank: new_rank,
            context_length,
            context_buckets,
            vocabulary: vocabulary.names,
            coefficients: (0..context_buckets * new_rank)
                .map(|index| ((mix64(seed ^ index as u64) % 2001) as f32 / 100_000.0) - 0.01)
                .collect(),
            bias: vec![0.0; vocabulary_size],
            ttt_e2e: recurrent_mode,
            recurrent: recurrent_mode.then(|| {
                initialize_recurrent_mixer_with_composition_and_projection_mode(
                    seed,
                    vocabulary_size,
                    &recurrent_architecture,
                    projection_mode,
                )
            }),
            media_projectors: None,
            tokenizer: None,
        },
    };
    validate_model(&model)?;
    let evaluate_examples =
        |model: &SeededContextModel,
         hashed: &[(usize, usize)],
         recurrent: &Option<Vec<RecurrentExample>>| {
            match recurrent {
                Some(examples) => evaluate_recurrent(model, examples),
                None => evaluate(model, hashed),
            }
        };
    let initial_train_loss = evaluate_examples(&model, &training, &recurrent_training).0;
    let (initial_validation_loss, initial_validation_accuracy_percent) =
        evaluate_examples(&model, &validation, &recurrent_validation);
    let mut order = (0..training.len()).collect::<Vec<_>>();
    // Standard training preserves its original corpus-derived order. Seed comparisons derive
    // order from training text only, so the final holdout cannot affect any candidate's SGD.
    let shuffle_seed = match split_plan {
        SplitPlan::StandardTrainValidation => {
            bytes.iter().fold(0x5452_4149_4e00_0001, |state, byte| {
                mix64(state ^ u64::from(*byte))
            })
        }
        SplitPlan::SeedSearchThreeWay | SplitPlan::SeedSearchThreeWayRecurrent => characters
            [..training_end]
            .iter()
            .fold(0x5452_4149_4e00_0001, |state, character| {
                mix64(state ^ u64::from(*character as u32))
            }),
    };
    let mut shuffle = SplitMix64(shuffle_seed);
    let mut final_train_loss = initial_train_loss;
    let mut final_validation_loss = initial_validation_loss;
    let mut final_validation_accuracy_percent = initial_validation_accuracy_percent;
    let mut epochs_completed = 0;
    let mut cancelled = false;
    let mut history = Vec::with_capacity(epochs);
    let training_started = Instant::now();

    for epoch in 0..epochs {
        if cancellation.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            cancelled = true;
            break;
        }
        for index in (1..order.len()).rev() {
            let other = shuffle.index(index + 1);
            order.swap(index, other);
        }
        if let Some(examples) = &recurrent_training {
            for index in &order {
                train_recurrent_one(&mut model, &examples[*index], learning_rate);
            }
        } else {
            for index in &order {
                train_one(&mut model, training[*index], learning_rate);
            }
        }
        (final_train_loss, _) = evaluate_examples(&model, &training, &recurrent_training);
        (final_validation_loss, final_validation_accuracy_percent) =
            evaluate_examples(&model, &validation, &recurrent_validation);
        let epoch_report = TrainingProgress {
            epoch: epoch + 1,
            epochs,
            train_loss: final_train_loss,
            validation_loss: final_validation_loss,
            validation_accuracy_percent: final_validation_accuracy_percent,
            elapsed_seconds: training_started.elapsed().as_secs_f64(),
            training_examples_per_second: training.len() as f64 * (epoch + 1) as f64
                / training_started.elapsed().as_secs_f64().max(f64::EPSILON),
        };
        epochs_completed = epoch + 1;
        history.push(epoch_report.clone());
        progress(epoch_report);
    }

    Ok(TrainingReport {
        model,
        continued_from_existing_model,
        epochs_completed,
        cancelled,
        training_examples: training.len(),
        validation_examples: validation.len(),
        source_bytes_read,
        source_files_read,
        source_truncated,
        initial_train_loss,
        final_train_loss,
        initial_validation_loss,
        final_validation_loss,
        final_validation_accuracy_percent,
        history,
    })
}

struct Vocabulary {
    names: Vec<String>,
    id_by_character: HashMap<char, usize>,
}

fn build_vocabulary(training_characters: &[char]) -> Vocabulary {
    let mut counts = HashMap::<char, usize>::new();
    for character in training_characters {
        *counts.entry(*character).or_default() += 1;
    }
    let mut frequent = counts.into_iter().collect::<Vec<_>>();
    frequent.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let mut names = vec!["<unk>".to_string()];
    let mut id_by_character = HashMap::new();
    for (character, _) in frequent.into_iter().take(MAX_VOCAB - 1) {
        let index = names.len();
        names.push(character.to_string());
        id_by_character.insert(character, index);
    }
    Vocabulary {
        names,
        id_by_character,
    }
}

fn vocabulary_from_model(model: &SeededContextModel) -> Vocabulary {
    let names = model.vocabulary.clone();
    let id_by_character = names
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(index, token)| token.chars().next().map(|character| (character, index)))
        .collect();
    Vocabulary {
        names,
        id_by_character,
    }
}

fn sample_context_examples(
    token_ids: &[usize],
    target_start: usize,
    target_end_exclusive: usize,
    context_length: usize,
    context_buckets: usize,
    vocabulary_size: usize,
) -> Vec<(usize, usize)> {
    let start = target_start.max(1).min(token_ids.len());
    let end_exclusive = target_end_exclusive.min(token_ids.len());
    let available = end_exclusive.saturating_sub(start);
    if available == 0 {
        return Vec::new();
    }
    let stride = available.div_ceil(MAX_EXAMPLES_PER_SPLIT).max(1);
    (start..end_exclusive)
        .step_by(stride)
        .map(|target_index| {
            let context_start = target_index.saturating_sub(context_length);
            let context = &token_ids[context_start..target_index];
            (
                context_bucket(context, context_length, context_buckets, vocabulary_size),
                token_ids[target_index],
            )
        })
        .collect()
}

#[derive(Clone)]
pub(crate) struct RecurrentExample {
    pub(crate) context_ids: Vec<usize>,
    pub(crate) context_bucket: usize,
    pub(crate) target: usize,
}

struct RecurrentForward {
    logits: Vec<f32>,
    hidden_states: Vec<Vec<f32>>,
    readout_hidden: Vec<f32>,
    adapter_caches: Vec<PostStackForwardCache>,
    sulora_stack_cache: Option<SuLoraStackForwardCache>,
    #[cfg(test)]
    rosa_cache: Option<RosaForwardCache>,
    #[cfg(test)]
    rosa_input_start: Option<usize>,
    layer_caches: Vec<RecurrentLayerForward>,
}

enum PostStackForwardCache {
    SeededLegacy {
        input: Vec<f32>,
        features: Vec<f32>,
    },
    Rosa {
        input_start: usize,
        cache: RosaForwardCache,
    },
    MosLora {
        input: Vec<f32>,
        cache: MosLoraForwardCache,
    },
    SuLora {
        inputs: Vec<Vec<f32>>,
        cache: SuLoraForwardCache,
    },
}

struct SuLoraStackForwardCache {
    after_layer_count: usize,
    inputs: Vec<Vec<f32>>,
    cache: SuLoraForwardCache,
}

enum PostStackGradients {
    SeededLegacy(SeededAdapterGradients),
    Rosa(RosaGradients),
    MosLora(MosLoraGradients),
    SuLora(SuLoraGradients),
}

#[cfg(test)]
fn map_rosa_input_gradients(
    input_gradients: &[Vec<f32>],
    window_start: usize,
    sequence_length: usize,
    hidden_dim: usize,
) -> Vec<Vec<f32>> {
    let mut mapped = vec![vec![0.0; hidden_dim]; sequence_length];
    for (time, gradient) in input_gradients.iter().enumerate() {
        assert_eq!(gradient.len(), hidden_dim);
        let destination = window_start + time;
        assert!(destination < sequence_length);
        mapped[destination].clone_from(gradient);
    }
    mapped
}

struct RecurrentLayerForward {
    inputs: Vec<Vec<f32>>,
    mixer_outputs: Vec<Vec<f32>>,
    residual: bool,
    cache: RecurrentLayerCache,
}

enum RecurrentLayerCache {
    TanhRnn(Option<MaterializedTanhRnnProjection>),
    Liv(LivForwardCache),
    GatedDelta(GatedDeltaForwardCache),
    StateMatrix(StateMatrixForwardCache),
    TttHiddenState(TttHiddenStateForwardCache),
    Jepa(JepaForwardCache),
    Titans(TitansForwardCache),
    Rma(RmaForwardCache),
    Rosa {
        input_start: usize,
        cache: RosaForwardCache,
    },
}

struct JepaStepCache {
    previous_state: Vec<f32>,
    hidden: Vec<f32>,
}

struct JepaForwardCache {
    steps: Vec<JepaStepCache>,
}

struct LivStepCache {
    input: Vec<f32>,
    gate_b: Vec<f32>,
    gate_c: Vec<f32>,
    content: Vec<f32>,
    gated_input: Vec<f32>,
    convolution: Vec<f32>,
}

struct LivForwardCache {
    steps: Vec<LivStepCache>,
}

struct LivConvolutionGradients {
    input_projection: Vec<f32>,
    convolution_weights: Vec<f32>,
    output_projection: Vec<f32>,
    embeddings: Vec<Vec<f32>>,
}

/// Small clean-room form of the LFM2 short-convolution mixer. The configured kernel is
/// left-padded causally; no activation, bias, norm, residual, attention, or feed-forward layer is implied.
fn liv_forward(
    mixer: &LivConvolutionMixer,
    embedding_dim: usize,
    hidden_dim: usize,
    embeddings: &[Vec<f32>],
) -> (Vec<Vec<f32>>, LivForwardCache) {
    let projection_block = hidden_dim * embedding_dim;
    let mut outputs = Vec::with_capacity(embeddings.len());
    let mut steps: Vec<LivStepCache> = Vec::with_capacity(embeddings.len());
    for (time, input) in embeddings.iter().enumerate() {
        debug_assert_eq!(input.len(), embedding_dim);
        let mut gate_b = vec![0.0; hidden_dim];
        let mut gate_c = vec![0.0; hidden_dim];
        let mut content = vec![0.0; hidden_dim];
        for unit in 0..hidden_dim {
            for (dimension, value) in input.iter().copied().enumerate() {
                gate_b[unit] += mixer.input_projection[unit * embedding_dim + dimension] * value;
                gate_c[unit] += mixer.input_projection
                    [projection_block + unit * embedding_dim + dimension]
                    * value;
                content[unit] += mixer.input_projection
                    [2 * projection_block + unit * embedding_dim + dimension]
                    * value;
            }
        }
        let gated_input = gate_b
            .iter()
            .zip(&content)
            .map(|(gate, value)| gate * value)
            .collect::<Vec<_>>();
        let mut convolution = vec![0.0; hidden_dim];
        for unit in 0..hidden_dim {
            for tap in 0..mixer.convolution_width {
                let source = time as isize + tap as isize - (mixer.convolution_width - 1) as isize;
                if source >= 0 {
                    let source = source as usize;
                    let source_value = if source == time {
                        gated_input[unit]
                    } else {
                        steps[source].gated_input[unit]
                    };
                    convolution[unit] += mixer.convolution_weights
                        [unit * mixer.convolution_width + tap]
                        * source_value;
                }
            }
        }
        let gated_convolution = gate_c
            .iter()
            .zip(&convolution)
            .map(|(gate, value)| gate * value)
            .collect::<Vec<_>>();
        let mut output = vec![0.0; hidden_dim];
        for (row, value) in output.iter_mut().enumerate() {
            for (column, input_value) in gated_convolution.iter().copied().enumerate() {
                *value += mixer.output_projection[row * hidden_dim + column] * input_value;
            }
        }
        outputs.push(output);
        steps.push(LivStepCache {
            input: input.clone(),
            gate_b,
            gate_c,
            content,
            gated_input,
            convolution,
        });
    }
    (outputs, LivForwardCache { steps })
}

#[cfg(test)]
fn liv_backward(
    mixer: &LivConvolutionMixer,
    embedding_dim: usize,
    hidden_dim: usize,
    cache: &LivForwardCache,
    final_output_gradient: &[f32],
) -> LivConvolutionGradients {
    let mut output_gradients = vec![vec![0.0; hidden_dim]; cache.steps.len()];
    if let Some(last) = output_gradients.last_mut() {
        last.copy_from_slice(final_output_gradient);
    }
    liv_backward_sequence(mixer, embedding_dim, hidden_dim, cache, &output_gradients)
}

fn liv_backward_sequence(
    mixer: &LivConvolutionMixer,
    embedding_dim: usize,
    hidden_dim: usize,
    cache: &LivForwardCache,
    output_gradients: &[Vec<f32>],
) -> LivConvolutionGradients {
    debug_assert_eq!(output_gradients.len(), cache.steps.len());
    debug_assert!(output_gradients
        .iter()
        .all(|gradient| gradient.len() == hidden_dim));
    if !cache.steps.is_empty() && embedding_dim > 0 && hidden_dim > 0 && mixer.convolution_width > 0
    {
        static PHYSICAL_GPU_AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prefer_gpu = *PHYSICAL_GPU_AVAILABLE.get_or_init(|| {
            let info = crate::gpu::probe();
            info.available && !info.device_type.eq_ignore_ascii_case("cpu")
        });
        if prefer_gpu {
            let inputs: Vec<f32> = cache
                .steps
                .iter()
                .flat_map(|step| step.input.iter().copied())
                .collect();
            let gate_b: Vec<f32> = cache
                .steps
                .iter()
                .flat_map(|step| step.gate_b.iter().copied())
                .collect();
            let gate_c: Vec<f32> = cache
                .steps
                .iter()
                .flat_map(|step| step.gate_c.iter().copied())
                .collect();
            let content: Vec<f32> = cache
                .steps
                .iter()
                .flat_map(|step| step.content.iter().copied())
                .collect();
            let gated_input: Vec<f32> = cache
                .steps
                .iter()
                .flat_map(|step| step.gated_input.iter().copied())
                .collect();
            let convolution: Vec<f32> = cache
                .steps
                .iter()
                .flat_map(|step| step.convolution.iter().copied())
                .collect();
            let output_gradients: Vec<f32> = output_gradients
                .iter()
                .flat_map(|gradient| gradient.iter().copied())
                .collect();
            if let Ok(backward) = crate::gpu_liv_backward::liv_backward_sequence_with_fallback(
                cache.steps.len(),
                embedding_dim,
                hidden_dim,
                mixer.convolution_width,
                &inputs,
                &gate_b,
                &gate_c,
                &content,
                &gated_input,
                &convolution,
                &mixer.input_projection,
                &mixer.convolution_weights,
                &mixer.output_projection,
                &output_gradients,
                true,
            ) {
                let embeddings = backward
                    .embeddings
                    .chunks_exact(embedding_dim)
                    .map(|row| row.to_vec())
                    .collect();
                return LivConvolutionGradients {
                    input_projection: backward.input_projection,
                    convolution_weights: backward.convolution_weights,
                    output_projection: backward.output_projection,
                    embeddings,
                };
            }
        }
    }
    let projection_block = hidden_dim * embedding_dim;
    let mut input_projection = vec![0.0; mixer.input_projection.len()];
    let mut convolution_weights = vec![0.0; mixer.convolution_weights.len()];
    let mut output_projection = vec![0.0; mixer.output_projection.len()];
    let mut embeddings = vec![vec![0.0; embedding_dim]; cache.steps.len()];
    let mut gated_input_gradients = vec![vec![0.0; hidden_dim]; cache.steps.len()];

    for time in (0..cache.steps.len()).rev() {
        let step = &cache.steps[time];
        let output_gradient = &output_gradients[time];
        let mut gated_convolution_gradient = vec![0.0; hidden_dim];
        for (row, row_gradient) in output_gradient.iter().copied().enumerate() {
            for (column, gated_gradient) in gated_convolution_gradient.iter_mut().enumerate() {
                let parameter = row * hidden_dim + column;
                output_projection[parameter] +=
                    row_gradient * step.gate_c[column] * step.convolution[column];
                *gated_gradient += mixer.output_projection[parameter] * row_gradient;
            }
        }

        for unit in 0..hidden_dim {
            let gate_c_gradient = gated_convolution_gradient[unit] * step.convolution[unit];
            let convolution_gradient = gated_convolution_gradient[unit] * step.gate_c[unit];
            for tap in 0..mixer.convolution_width {
                let source = time as isize + tap as isize - (mixer.convolution_width - 1) as isize;
                if source >= 0 {
                    let source = source as usize;
                    let parameter = unit * mixer.convolution_width + tap;
                    convolution_weights[parameter] +=
                        convolution_gradient * cache.steps[source].gated_input[unit];
                    gated_input_gradients[source][unit] +=
                        convolution_gradient * mixer.convolution_weights[parameter];
                }
            }

            let gated_gradient = gated_input_gradients[time][unit];
            let gate_b_gradient = gated_gradient * step.content[unit];
            let content_gradient = gated_gradient * step.gate_b[unit];
            for (dimension, embedding_gradient) in embeddings[time].iter_mut().enumerate() {
                let value = step.input[dimension];
                let b_parameter = unit * embedding_dim + dimension;
                let c_parameter = projection_block + b_parameter;
                let x_parameter = 2 * projection_block + b_parameter;
                input_projection[b_parameter] += gate_b_gradient * value;
                input_projection[c_parameter] += gate_c_gradient * value;
                input_projection[x_parameter] += content_gradient * value;
                *embedding_gradient += mixer.input_projection[b_parameter] * gate_b_gradient
                    + mixer.input_projection[c_parameter] * gate_c_gradient
                    + mixer.input_projection[x_parameter] * content_gradient;
            }
        }
    }

    LivConvolutionGradients {
        input_projection,
        convolution_weights,
        output_projection,
        embeddings,
    }
}

fn sample_recurrent_examples(
    token_ids: &[usize],
    target_start: usize,
    target_end_exclusive: usize,
    context_length: usize,
    context_buckets: usize,
    vocabulary_size: usize,
) -> Vec<RecurrentExample> {
    let start = target_start.max(1).min(token_ids.len());
    let end = target_end_exclusive.min(token_ids.len());
    let available = end.saturating_sub(start);
    if available == 0 {
        return Vec::new();
    }
    let stride = available.div_ceil(MAX_EXAMPLES_PER_SPLIT).max(1);
    (start..end)
        .step_by(stride)
        .map(|target_index| {
            let context_start = target_index.saturating_sub(context_length);
            let context_ids = token_ids[context_start..target_index].to_vec();
            let context_bucket = context_bucket(
                &context_ids,
                context_length,
                context_buckets,
                vocabulary_size,
            );
            RecurrentExample {
                context_ids,
                context_bucket,
                target: token_ids[target_index],
            }
        })
        .collect()
}

#[cfg(test)]
fn initialize_recurrent_mixer(seed: u64, vocabulary_size: usize) -> DifferentiableRecurrentMixer {
    initialize_recurrent_mixer_with_shape(
        seed,
        vocabulary_size,
        RecurrentArchitectureConfig::default(),
    )
}

#[cfg(test)]
fn initialize_recurrent_mixer_with_shape(
    seed: u64,
    vocabulary_size: usize,
    architecture: RecurrentArchitectureConfig,
) -> DifferentiableRecurrentMixer {
    initialize_recurrent_mixer_with_composition(
        seed,
        vocabulary_size,
        &RecurrentCompositionConfig::from(architecture),
    )
}

pub(crate) fn initialize_recurrent_mixer_with_composition(
    seed: u64,
    vocabulary_size: usize,
    architecture: &RecurrentCompositionConfig,
) -> DifferentiableRecurrentMixer {
    initialize_recurrent_mixer_with_composition_and_projection_mode(
        seed,
        vocabulary_size,
        architecture,
        TanhRnnProjectionMode::Dense,
    )
}

fn initialize_recurrent_mixer_with_composition_and_projection_mode(
    seed: u64,
    vocabulary_size: usize,
    architecture: &RecurrentCompositionConfig,
    projection_mode: TanhRnnProjectionMode,
) -> DifferentiableRecurrentMixer {
    let embedding_dim = architecture.embedding_dim;
    let hidden_dim = architecture.hidden_dim;
    let liv_convolution_widths = architecture.effective_liv_convolution_widths();
    let ttt_hidden_state_configs = architecture.effective_ttt_hidden_state_configs();
    let titans_configs = architecture.effective_titans_configs();
    let rma_configs = architecture.effective_rma_configs();
    let first_kind = architecture.mixer_kinds[0];
    let first = initialize_recurrent_layer_with_projection_mode(
        seed,
        first_kind,
        embedding_dim,
        hidden_dim,
        liv_convolution_widths[0],
        ttt_hidden_state_configs[0],
        titans_configs[0],
        rma_configs[0],
        architecture.rosa_input_gradient_tau_micros,
        projection_mode,
    );
    let additional_layers = architecture
        .mixer_kinds
        .iter()
        .copied()
        .enumerate()
        .skip(1)
        .map(|(index, kind)| {
            let layer_seed = mix64(seed ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let layer = initialize_recurrent_layer_with_projection_mode(
                layer_seed,
                kind,
                hidden_dim,
                hidden_dim,
                liv_convolution_widths[index],
                ttt_hidden_state_configs[index],
                titans_configs[index],
                rma_configs[index],
                architecture.rosa_input_gradient_tau_micros,
                projection_mode,
            );
            RecurrentMixerLayer {
                mixer_kind: layer.mixer_kind,
                input_dim: layer.input_dim,
                hidden_dim: layer.hidden_dim,
                input_weights: layer.input_weights,
                recurrent_weights: layer.recurrent_weights,
                seeded_tanh_projection: layer.seeded_tanh_projection,
                hidden_bias: layer.hidden_bias,
                liv: layer.liv,
                gated_delta: layer.gated_delta,
                state_matrix: layer.state_matrix,
                ttt_hidden_state: layer.ttt_hidden_state,
                rosa: layer.rosa,
                jepa: layer.jepa,
                jepa_ema: layer.jepa_ema,
                titans: layer.titans,
                rma: layer.rma,
            }
        })
        .collect();
    DifferentiableRecurrentMixer {
        mixer_kind: first.mixer_kind,
        embedding_dim,
        hidden_dim,
        embeddings: (0..vocabulary_size * embedding_dim)
            .map(|index| recurrent_parameter_init(seed, index, 0x454d_4245_4444_494e))
            .collect(),
        input_weights: first.input_weights,
        recurrent_weights: first.recurrent_weights,
        seeded_tanh_projection: first.seeded_tanh_projection,
        hidden_bias: first.hidden_bias,
        liv: first.liv,
        gated_delta: first.gated_delta,
        state_matrix: first.state_matrix,
        ttt_hidden_state: first.ttt_hidden_state,
        rosa: first.rosa,
        jepa: first.jepa,
        jepa_ema: first.jepa_ema,
        titans: first.titans,
        rma: first.rma,
        additional_layers,
        adapter: architecture.adapter.map(|config| {
            SeededLowRankAdapter::new(seed, hidden_dim, hidden_dim, config)
                .expect("validated adapter configuration")
        }),
        moslora_adapter: architecture.moslora_adapter.map(|config| {
            MosLoraAdapter::new(seed, hidden_dim, hidden_dim, config)
                .expect("validated MoSLoRA configuration")
        }),
        sulora_adapter: architecture.sulora_adapter.map(|config| {
            SuLoraAdapter::new(seed, hidden_dim, hidden_dim, config)
                .expect("validated SuLoRA configuration")
        }),
        sulora_stack_position: architecture.sulora_stack_position,
        rosa_adapter: architecture.rosa_adapter.then(|| {
            RosaInspiredAdapter::new_with_input_gradient_tau(
                hidden_dim,
                architecture.rosa_input_gradient_tau_micros,
            )
            .expect("validated ROSA configuration")
        }),
        adapter_order: architecture.effective_adapter_order(),
    }
}

fn initialize_recurrent_layer_with_projection_mode(
    seed: u64,
    mixer_kind: RunnableMixerKind,
    input_dim: usize,
    hidden_dim: usize,
    liv_convolution_width: Option<usize>,
    ttt_hidden_state_config: Option<TttHiddenStateConfig>,
    titans_config: Option<TitansLayerConfig>,
    rma_config: Option<RmaLayerConfig>,
    rosa_input_gradient_tau_micros: u32,
    projection_mode: TanhRnnProjectionMode,
) -> RecurrentMixerLayer {
    let mut layer = RecurrentMixerLayer {
        mixer_kind,
        input_dim,
        hidden_dim,
        input_weights: Vec::new(),
        recurrent_weights: Vec::new(),
        seeded_tanh_projection: None,
        hidden_bias: Vec::new(),
        liv: None,
        gated_delta: None,
        state_matrix: None,
        ttt_hidden_state: None,
        rosa: None,
        jepa: None,
        jepa_ema: None,
        titans: None,
        rma: None,
    };
    match mixer_kind {
        RunnableMixerKind::TanhRnn => {
            match projection_mode {
                TanhRnnProjectionMode::Dense => {
                    layer.input_weights = (0..hidden_dim * input_dim)
                        .map(|index| seeded_tanh_input_base_weight(seed, index))
                        .collect();
                    layer.recurrent_weights = (0..hidden_dim * hidden_dim)
                        .map(|index| seeded_tanh_recurrent_base_weight(seed, index))
                        .collect();
                }
                TanhRnnProjectionMode::SeededLowRankResidual { residual_rank } => {
                    layer.seeded_tanh_projection = Some(initialize_seeded_tanh_rnn_projection(
                        seed,
                        input_dim,
                        hidden_dim,
                        residual_rank,
                    ));
                }
            }
            layer.hidden_bias = vec![0.0; hidden_dim];
        }
        RunnableMixerKind::LivConvolution => {
            let convolution_width =
                liv_convolution_width.expect("validated LIV convolution width is configured");
            layer.liv = Some(LivConvolutionMixer {
                input_projection: (0..3 * hidden_dim * input_dim)
                    .map(|index| recurrent_parameter_init(seed, index, 0x4c49_565f_494e_5052) * 8.0)
                    .collect(),
                convolution_width,
                convolution_weights: (0..hidden_dim * convolution_width)
                    .map(|index| recurrent_parameter_init(seed, index, 0x4c49_565f_434f_4e56) * 6.0)
                    .collect(),
                output_projection: (0..hidden_dim * hidden_dim)
                    .map(|index| recurrent_parameter_init(seed, index, 0x4c49_565f_4f55_5450) * 6.0)
                    .collect(),
            });
        }
        RunnableMixerKind::GatedDeltaNet => {
            layer.gated_delta = Some(
                GatedDeltaMixer::new(seed, input_dim, hidden_dim)
                    .expect("validated Gated DeltaNet dimensions"),
            );
        }
        RunnableMixerKind::StateMatrix => {
            layer.state_matrix = Some(
                StateMatrixMixer::new(seed, input_dim, hidden_dim)
                    .expect("validated State Matrix dimensions"),
            );
        }
        RunnableMixerKind::TttE2eHiddenState => {
            layer.ttt_hidden_state = Some(TttHiddenStateMixer::new(
                seed,
                input_dim,
                hidden_dim,
                ttt_hidden_state_config.expect("validated TTT-E2E Hidden State configuration"),
            ));
        }
        RunnableMixerKind::Rosa => {
            layer.rosa = Some(
                RosaInspiredAdapter::new_with_input_gradient_tau(
                    hidden_dim,
                    rosa_input_gradient_tau_micros,
                )
                .expect("validated ROSA recurrence configuration"),
            );
        }
        RunnableMixerKind::JepaPredictor => {
            let predictor = StatePredictor::new(
                hidden_dim,
                input_dim,
                hidden_dim.saturating_mul(2),
                false,
                seed ^ crate::jepa::STATE_PREDICTOR_SEED_SALT,
            );
            // EMA target starts as an exact copy of the online predictor.
            layer.jepa_ema = Some(predictor.clone());
            layer.jepa = Some(predictor);
        }
        RunnableMixerKind::Titans => {
            debug_assert_eq!(input_dim, hidden_dim);
            let config = titans_config
                .expect("validated Titans configuration")
                .to_titans_config(hidden_dim);
            layer.titans = Some(
                TitansMemory::new(seed ^ 0x7469_7461_6e73_5f6c, config)
                    .expect("validated Titans dimensions"),
            );
        }
        RunnableMixerKind::Rma => {
            debug_assert_eq!(input_dim, hidden_dim);
            let config = rma_config
                .expect("validated RMA configuration")
                .to_rma_config(hidden_dim);
            layer.rma = Some(
                RmaMixer::new(seed ^ 0x726d_615f_6c61_7965, config)
                    .expect("validated RMA dimensions"),
            );
        }
    }
    layer
}

const TANH_RNN_INPUT_GENERATOR_SALT: u64 = crate::procedural::TANH_RNN_INPUT_GENERATOR_SALT;
const TANH_RNN_RECURRENT_GENERATOR_SALT: u64 = crate::procedural::TANH_RNN_RECURRENT_GENERATOR_SALT;

pub(crate) fn seeded_tanh_input_base_weight(seed: u64, index: usize) -> f32 {
    recurrent_parameter_init(seed, index, TANH_RNN_INPUT_GENERATOR_SALT)
}

pub(crate) fn seeded_tanh_recurrent_base_weight(seed: u64, index: usize) -> f32 {
    recurrent_parameter_init(seed, index, TANH_RNN_RECURRENT_GENERATOR_SALT)
}

fn initialize_seeded_tanh_rnn_projection(
    seed: u64,
    input_dim: usize,
    hidden_dim: usize,
    residual_rank: usize,
) -> SeededTanhRnnProjection {
    debug_assert!((1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&residual_rank));
    SeededTanhRnnProjection {
        generator_version: 1,
        seed,
        residual_rank,
        input_left: (0..hidden_dim * residual_rank)
            .map(|index| recurrent_parameter_init(seed, index, 0x5345_4544_494e_4c46) * 4.0)
            .collect(),
        input_right: vec![0.0; residual_rank * input_dim],
        recurrent_left: (0..hidden_dim * residual_rank)
            .map(|index| recurrent_parameter_init(seed, index, 0x5345_4544_5245_4c46) * 4.0)
            .collect(),
        recurrent_right: vec![0.0; residual_rank * hidden_dim],
    }
}

fn recurrent_parameter_init(seed: u64, index: usize, salt: u64) -> f32 {
    crate::procedural::seeded_tanh_rnn_base_weight(seed, index, salt)
}

#[cfg(test)]
fn recurrent_forward(model: &SeededContextModel, example: &RecurrentExample) -> RecurrentForward {
    let mixer = model
        .recurrent
        .as_ref()
        .expect("recurrent parameters required");
    let embeddings = example
        .context_ids
        .iter()
        .map(|token| {
            let start = token * mixer.embedding_dim;
            mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
        })
        .collect::<Vec<_>>();
    recurrent_forward_with_embeddings(model, example, &embeddings, None)
}

fn recurrent_forward_with_embeddings(
    model: &SeededContextModel,
    example: &RecurrentExample,
    embeddings: &[Vec<f32>],
    fast_bias: Option<&[f32]>,
) -> RecurrentForward {
    recurrent_forward_with_projection_cache(model, example, embeddings, fast_bias, None)
}

fn recurrent_forward_with_projection_cache(
    model: &SeededContextModel,
    example: &RecurrentExample,
    embeddings: &[Vec<f32>],
    fast_bias: Option<&[f32]>,
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
) -> RecurrentForward {
    recurrent_forward_with_projection_cache_and_readout_row_block(
        model,
        example,
        embeddings,
        fast_bias,
        projection_cache,
        None,
    )
}

fn recurrent_forward_with_projection_cache_and_readout_row_block(
    model: &SeededContextModel,
    example: &RecurrentExample,
    embeddings: &[Vec<f32>],
    fast_bias: Option<&[f32]>,
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
    projection_row_block: Option<usize>,
) -> RecurrentForward {
    let mixer = model
        .recurrent
        .as_ref()
        .expect("recurrent parameters required");
    let (hidden_states, layer_caches, sulora_stack_cache) =
        mixer_forward_sequence_with_projection_cache(mixer, embeddings, projection_cache);
    let recurrent_outputs = &hidden_states[1..];
    let mut adapted_states = recurrent_outputs.to_vec();
    let mut adapter_caches = Vec::with_capacity(mixer.adapter_order.len());
    for kind in &mixer.adapter_order {
        if adapted_states.is_empty() {
            break;
        }
        if *kind == PostStackAdapterKind::SuLora && mixer.sulora_stack_position.is_some() {
            continue;
        }
        match kind {
            PostStackAdapterKind::SeededLegacy => {
                let adapter = mixer
                    .adapter
                    .as_ref()
                    .expect("adapter order matches enabled legacy adapter");
                let input = adapted_states
                    .last()
                    .expect("initial hidden state exists")
                    .clone();
                let (delta, features) = adapter.forward(&input);
                let output = adapted_states.last_mut().unwrap();
                for (value, residual) in output.iter_mut().zip(delta) {
                    *value += residual;
                }
                adapter_caches.push(PostStackForwardCache::SeededLegacy { input, features });
            }
            PostStackAdapterKind::Rosa => {
                let adapter = mixer
                    .rosa_adapter
                    .as_ref()
                    .expect("adapter order matches enabled ROSA adapter");
                let start = adapted_states.len().saturating_sub(MAX_ROSA_SEQUENCE_STEPS);
                let (adapted, cache) = adapter
                    .forward(&adapted_states[start..])
                    .expect("validated bounded ROSA sequence");
                adapted_states[start..].clone_from_slice(&adapted);
                adapter_caches.push(PostStackForwardCache::Rosa {
                    input_start: start,
                    cache,
                });
            }
            PostStackAdapterKind::MosLora => {
                let adapter = mixer
                    .moslora_adapter
                    .as_ref()
                    .expect("adapter order matches enabled MoSLoRA adapter");
                let input = adapted_states
                    .last()
                    .expect("initial hidden state exists")
                    .clone();
                let (delta, cache) = adapter.forward(&input);
                let output = adapted_states.last_mut().unwrap();
                for (value, residual) in output.iter_mut().zip(delta) {
                    *value += residual;
                }
                adapter_caches.push(PostStackForwardCache::MosLora { input, cache });
            }
            PostStackAdapterKind::SuLora => {
                let adapter = mixer
                    .sulora_adapter
                    .as_ref()
                    .expect("adapter order matches enabled SuLoRA adapter");
                let inputs = adapted_states.clone();
                let (deltas, cache) = adapter
                    .forward(&inputs)
                    .expect("validated non-empty SuLoRA sequence");
                for (state, delta) in adapted_states.iter_mut().zip(deltas) {
                    for (value, residual) in state.iter_mut().zip(delta) {
                        *value += residual;
                    }
                }
                adapter_caches.push(PostStackForwardCache::SuLora { inputs, cache });
            }
        }
    }
    let readout_hidden = adapted_states
        .last()
        .cloned()
        .unwrap_or_else(|| vec![0.0; mixer.hidden_dim]);
    #[cfg(test)]
    let rosa_cache = adapter_caches.iter().find_map(|cache| match cache {
        PostStackForwardCache::Rosa { cache, .. } => Some(cache.clone()),
        _ => None,
    });
    #[cfg(test)]
    let rosa_input_start = adapter_caches.iter().find_map(|cache| match cache {
        PostStackForwardCache::Rosa { input_start, .. } => Some(*input_start),
        _ => None,
    });
    let logits = if let Some(row_block) = projection_row_block {
        recurrent_readout_logits_with_projection_row_block(
            model,
            example.context_bucket,
            &readout_hidden,
            fast_bias,
            row_block,
        )
        .expect("validated recurrent row-block readout inputs")
    } else {
        recurrent_readout_logits(model, example.context_bucket, &readout_hidden, fast_bias)
    };
    RecurrentForward {
        logits,
        hidden_states,
        readout_hidden,
        adapter_caches,
        sulora_stack_cache,
        #[cfg(test)]
        rosa_cache,
        #[cfg(test)]
        rosa_input_start,
        layer_caches,
    }
}

fn recurrent_readout_logits(
    model: &SeededContextModel,
    context_bucket: usize,
    readout_hidden: &[f32],
    fast_bias: Option<&[f32]>,
) -> Vec<f32> {
    let hidden_dim = model
        .recurrent
        .as_ref()
        .expect("recurrent parameters required for readout")
        .hidden_dim;
    let normalization = (hidden_dim as f32).sqrt().recip();
    let mut logits = model.bias.clone();
    let row = context_bucket * model.rank;
    for basis in 0..model.rank {
        let feature = readout_hidden
            .iter()
            .enumerate()
            .map(|(unit, activation)| {
                activation
                    * generated_trit(model.seed ^ RNN_PROJECTION_SEED_SALT, unit, basis, 0) as f32
                    * normalization
            })
            .sum::<f32>();
        for (output, logit) in logits.iter_mut().enumerate() {
            *logit += model.coefficients[row + basis]
                * feature
                * generated_trit(model.seed, context_bucket, output, basis) as f32;
        }
    }
    if let Some(fast_bias) = fast_bias {
        debug_assert_eq!(fast_bias.len(), logits.len());
        for ((logit, initial), adapted) in logits.iter_mut().zip(&model.bias).zip(fast_bias) {
            *logit += adapted - initial;
        }
    }
    logits
}

/// Opt-in compute-for-memory recurrent readout: materializes hidden->basis projection rows in
/// blocks (instead of per-trit on-the-fly access). Same math as `recurrent_readout_logits`.
/// This is a diagnostic/reference path; default inference remains unchanged.
pub fn recurrent_readout_logits_with_projection_row_block(
    model: &SeededContextModel,
    context_bucket: usize,
    readout_hidden: &[f32],
    fast_bias: Option<&[f32]>,
    projection_row_block: usize,
) -> Result<Vec<f32>, String> {
    validate_model(model)?;
    let hidden_dim = model
        .recurrent
        .as_ref()
        .map(|r| r.hidden_dim)
        .ok_or_else(|| "Model has no recurrent mixer (hidden_dim == 0).".to_string())?;
    if readout_hidden.len() != hidden_dim {
        return Err(format!(
            "Readout hidden length {} does not match model hidden_dim {}.",
            readout_hidden.len(),
            hidden_dim
        ));
    }
    if context_bucket >= model.context_buckets {
        return Err(format!(
            "Context bucket {} out of range ({} buckets).",
            context_bucket, model.context_buckets
        ));
    }
    let features =
        projection_basis_features_with_row_block(model, readout_hidden, projection_row_block)?;
    let mut logits = model.bias.clone();
    let row = context_bucket * model.rank;
    for basis in 0..model.rank {
        let feature = features[basis];
        for (output, logit) in logits.iter_mut().enumerate() {
            *logit += model.coefficients[row + basis]
                * feature
                * generated_trit(model.seed, context_bucket, output, basis) as f32;
        }
    }
    if let Some(fast_bias) = fast_bias {
        if fast_bias.len() != logits.len() {
            return Err(format!(
                "Fast bias length {} does not match vocabulary size {}.",
                fast_bias.len(),
                logits.len()
            ));
        }
        for ((logit, initial), adapted) in logits.iter_mut().zip(&model.bias).zip(fast_bias) {
            *logit += adapted - initial;
        }
    }
    Ok(logits)
}

/// Opt-in compute-for-memory recurrent probabilities: projection row-block + standard readout trits.
pub fn recurrent_probabilities_with_projection_row_block(
    model: &SeededContextModel,
    context_bucket: usize,
    readout_hidden: &[f32],
    projection_row_block: usize,
) -> Result<Vec<f32>, String> {
    let mut logits = recurrent_readout_logits_with_projection_row_block(
        model,
        context_bucket,
        readout_hidden,
        None,
        projection_row_block,
    )?;
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for logit in &mut logits {
        *logit = (*logit - maximum).exp();
        total += *logit;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err("Procedural model produced an invalid probability distribution.".to_string());
    }
    for probability in &mut logits {
        *probability /= total;
    }
    Ok(logits)
}

/// Adapt a private model clone using only next-character pairs wholly inside the observed prompt.
/// The next token being predicted is never an inner-loop target and the caller's model is unchanged.
fn ttt_adapt_model_for_context(
    model: &SeededContextModel,
    context_ids: &[usize],
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> SeededContextModel {
    let mut adapted = model.clone();
    if !adapted.ttt_e2e || adapted.recurrent.is_none() {
        return adapted;
    }
    if multimodal_input.is_some_and(|media| !media.tokens.is_empty()) {
        let embedding_dim = adapted.recurrent.as_ref().unwrap().embedding_dim;
        adapted
            .media_projectors
            .get_or_insert_with(|| TrainableMediaProjectors::identity(embedding_dim));
    }
    // Prevent recursive inner loops: each support gradient is evaluated at its current weights.
    adapted.ttt_e2e = false;
    for example in ttt_support_examples(&adapted, context_ids) {
        inner_update_all_parameters(
            &mut adapted,
            &example,
            multimodal_input,
            crate::ttt_e2e::INNER_LEARNING_RATE,
        );
    }
    adapted
}

fn ttt_support_examples(
    model: &SeededContextModel,
    context_ids: &[usize],
) -> Vec<RecurrentExample> {
    let first_target = context_ids
        .len()
        .saturating_sub(crate::ttt_e2e::MAX_INNER_STEPS);
    (first_target.max(1)..context_ids.len())
        .map(|target_index| {
            let support_context = context_ids[..target_index].to_vec();
            RecurrentExample {
                context_bucket: context_bucket(
                    &support_context,
                    model.context_length,
                    model.context_buckets,
                    model.vocabulary.len(),
                ),
                context_ids: support_context,
                target: context_ids[target_index],
            }
        })
        .collect()
}

fn visit_state_matrix_parameters(mixer: &mut StateMatrixMixer, visit: &mut impl FnMut(&mut f32)) {
    for values in [
        &mut mixer.key_projection,
        &mut mixer.key_bias,
        &mut mixer.value_projection,
        &mut mixer.value_bias,
        &mut mixer.query_projection,
        &mut mixer.query_bias,
        &mut mixer.row_retention_projection,
        &mut mixer.row_retention_bias,
        &mut mixer.column_retention_projection,
        &mut mixer.column_retention_bias,
        &mut mixer.write_projection,
    ] {
        for value in values {
            visit(value);
        }
    }
    visit(&mut mixer.write_bias);
    for values in [
        &mut mixer.initial_state,
        &mut mixer.readout_projection,
        &mut mixer.skip_projection,
        &mut mixer.output_bias,
    ] {
        for value in values {
            visit(value);
        }
    }
}

fn visit_layer_parameters(layer: &mut RecurrentMixerLayer, visit: &mut impl FnMut(&mut f32)) {
    for values in [&mut layer.input_weights, &mut layer.recurrent_weights] {
        for value in values {
            visit(value);
        }
    }
    if let Some(projection) = &mut layer.seeded_tanh_projection {
        for value in projection.parameters_mut() {
            visit(value);
        }
    }
    for value in &mut layer.hidden_bias {
        visit(value);
    }
    if let Some(liv) = &mut layer.liv {
        for values in [
            &mut liv.input_projection,
            &mut liv.convolution_weights,
            &mut liv.output_projection,
        ] {
            for value in values {
                visit(value);
            }
        }
    }
    if let Some(gated_delta) = &mut layer.gated_delta {
        for values in [
            &mut gated_delta.qkv_projection,
            &mut gated_delta.qkv_bias,
            &mut gated_delta.alpha_projection,
            &mut gated_delta.beta_projection,
        ] {
            for value in values {
                visit(value);
            }
        }
        visit(&mut gated_delta.alpha_bias);
        visit(&mut gated_delta.beta_bias);
    }
    if let Some(state_matrix) = &mut layer.state_matrix {
        visit_state_matrix_parameters(state_matrix, visit);
    }
    if let Some(ttt) = &mut layer.ttt_hidden_state {
        ttt.visit_parameters_mut(&mut |parameter, _is_rate| visit(parameter));
    }
    if let Some(rosa) = &mut layer.rosa {
        for value in rosa
            .embedding_zero
            .iter_mut()
            .chain(&mut rosa.embedding_one)
        {
            visit(value);
        }
    }
    if let Some(jepa) = &mut layer.jepa {
        visit_jepa_parameters(jepa, visit);
    }
    if let Some(titans) = &mut layer.titans {
        visit_titans_parameters(titans, visit);
    }
    if let Some(rma) = &mut layer.rma {
        visit_rma_parameters(rma, visit);
    }
}

/// Titans parameters live in a private flat vector; visit a copy in
/// `params_flat` order and write it back, preserving count and order for
/// the optimizer / parameter-vector machinery.
fn visit_titans_parameters(titans: &mut TitansMemory, visit: &mut impl FnMut(&mut f32)) {
    let mut parameters = titans.params_flat();
    for parameter in &mut parameters {
        visit(parameter);
    }
    titans
        .set_params_flat(&parameters)
        .expect("visited Titans parameters keep shape and finiteness");
}

/// RMA parameters likewise visit in `params_flat` order; `set_params_flat`
/// preserves the online-written slot delta over the learned initial slots.
fn visit_rma_parameters(rma: &mut RmaMixer, visit: &mut impl FnMut(&mut f32)) {
    let mut parameters = rma.params_flat();
    for parameter in &mut parameters {
        visit(parameter);
    }
    rma.set_params_flat(&parameters)
        .expect("visited RMA parameters keep shape and finiteness");
}

fn visit_jepa_parameters(predictor: &mut StatePredictor, visit: &mut impl FnMut(&mut f32)) {
    for values in [
        &mut predictor.w1,
        &mut predictor.b1,
        &mut predictor.w2,
        &mut predictor.b2,
    ] {
        for value in values {
            visit(value);
        }
    }
}

/// Visit all differentiable f32 parameters in a stable order. Discrete procedural seeds and
/// architecture/configuration integers are intentionally not treated as gradient parameters.
fn visit_trainable_parameters_with_media(
    model: &mut SeededContextModel,
    media_modalities: Option<&[InputModality]>,
    visit: &mut impl FnMut(&mut f32),
) {
    for values in [&mut model.coefficients, &mut model.bias] {
        for value in values {
            visit(value);
        }
    }
    if let Some(mixer) = &mut model.recurrent {
        for values in [
            &mut mixer.embeddings,
            &mut mixer.input_weights,
            &mut mixer.recurrent_weights,
        ] {
            for value in values {
                visit(value);
            }
        }
        if let Some(projection) = &mut mixer.seeded_tanh_projection {
            for value in projection.parameters_mut() {
                visit(value);
            }
        }
        for value in &mut mixer.hidden_bias {
            visit(value);
        }
        if let Some(liv) = &mut mixer.liv {
            for values in [
                &mut liv.input_projection,
                &mut liv.convolution_weights,
                &mut liv.output_projection,
            ] {
                for value in values {
                    visit(value);
                }
            }
        }
        if let Some(gated_delta) = &mut mixer.gated_delta {
            for values in [
                &mut gated_delta.qkv_projection,
                &mut gated_delta.qkv_bias,
                &mut gated_delta.alpha_projection,
                &mut gated_delta.beta_projection,
            ] {
                for value in values {
                    visit(value);
                }
            }
            visit(&mut gated_delta.alpha_bias);
            visit(&mut gated_delta.beta_bias);
        }
        if let Some(state_matrix) = &mut mixer.state_matrix {
            visit_state_matrix_parameters(state_matrix, visit);
        }
        if let Some(ttt) = &mut mixer.ttt_hidden_state {
            ttt.visit_parameters_mut(&mut |parameter, _is_rate| visit(parameter));
        }
        if let Some(rosa) = &mut mixer.rosa {
            for value in rosa
                .embedding_zero
                .iter_mut()
                .chain(&mut rosa.embedding_one)
            {
                visit(value);
            }
        }
        if let Some(jepa) = &mut mixer.jepa {
            visit_jepa_parameters(jepa, visit);
        }
        if let Some(titans) = &mut mixer.titans {
            visit_titans_parameters(titans, visit);
        }
        if let Some(rma) = &mut mixer.rma {
            visit_rma_parameters(rma, visit);
        }
        for layer in &mut mixer.additional_layers {
            visit_layer_parameters(layer, visit);
        }
        if let Some(adapter) = &mut mixer.adapter {
            for values in [&mut adapter.input_factors, &mut adapter.output_factors] {
                for value in values {
                    visit(value);
                }
            }
        }
        if let Some(adapter) = &mut mixer.moslora_adapter {
            for values in [
                &mut adapter.input_factors,
                &mut adapter.mixer,
                &mut adapter.output_factors,
            ] {
                for value in values {
                    visit(value);
                }
            }
        }
        if let Some(adapter) = &mut mixer.rosa_adapter {
            for values in [&mut adapter.embedding_zero, &mut adapter.embedding_one] {
                for value in values {
                    visit(value);
                }
            }
        }
        if let Some(adapter) = &mut mixer.sulora_adapter {
            for values in [&mut adapter.subspaces, &mut adapter.router] {
                for value in values {
                    visit(value);
                }
            }
        }
    }
    if let Some(projectors) = &mut model.media_projectors {
        for (modality, values) in [
            (InputModality::ImagePatch, &mut projectors.image),
            (InputModality::AudioChunk, &mut projectors.audio),
            (InputModality::VideoFramePatch, &mut projectors.video),
        ] {
            if media_modalities.is_none_or(|modalities| modalities.contains(&modality)) {
                for value in values {
                    visit(value);
                }
            }
        }
    }
}

#[cfg(test)]
fn visit_trainable_parameters(model: &mut SeededContextModel, visit: &mut impl FnMut(&mut f32)) {
    visit_trainable_parameters_with_media(model, None, visit);
}

fn visit_ttt_hidden_state_rates(model: &mut SeededContextModel, visit: &mut impl FnMut(&mut f32)) {
    let Some(mixer) = &mut model.recurrent else {
        return;
    };
    if let Some(ttt) = &mut mixer.ttt_hidden_state {
        visit(&mut ttt.inner_learning_rate);
    }
    for layer in &mut mixer.additional_layers {
        if let Some(ttt) = &mut layer.ttt_hidden_state {
            visit(&mut ttt.inner_learning_rate);
        }
    }
}

pub(crate) fn trainable_parameter_inner_rate_mask_for_media(
    model: &SeededContextModel,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> Vec<bool> {
    let modalities = modalities_in_input(multimodal_input);
    let mut copy = model.clone();
    let mut rate_addresses = Vec::new();
    visit_ttt_hidden_state_rates(&mut copy, &mut |rate| {
        rate_addresses.push(rate as *const f32);
    });
    let mut mask = Vec::with_capacity(model.parameter_count());
    visit_trainable_parameters_with_media(&mut copy, Some(&modalities), &mut |parameter| {
        let address = parameter as *const f32;
        mask.push(rate_addresses.iter().any(|rate| *rate == address));
    });
    debug_assert_eq!(
        mask.len(),
        trainable_parameter_vector_for_media(model, multimodal_input).len()
    );
    mask
}

fn clamp_ttt_hidden_state_rates(model: &mut SeededContextModel) {
    visit_ttt_hidden_state_rates(model, &mut |rate| {
        *rate = rate.clamp(
            crate::architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
            crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
        );
    });
}

fn modalities_in_input(media: Option<&ProjectedMultimodalInput>) -> Vec<InputModality> {
    let mut modalities = Vec::new();
    if let Some(media) = media {
        for token in &media.tokens {
            if !modalities.contains(&token.modality) {
                modalities.push(token.modality);
            }
        }
    }
    modalities
}

#[cfg(test)]
pub(crate) fn trainable_parameter_vector(model: &SeededContextModel) -> Vec<f32> {
    let mut copy = model.clone();
    let mut values = Vec::with_capacity(model.parameter_count());
    visit_trainable_parameters(&mut copy, &mut |parameter| values.push(*parameter));
    debug_assert_eq!(values.len(), model.parameter_count());
    values
}

#[cfg(test)]
pub(crate) fn set_trainable_parameter_vector(
    model: &mut SeededContextModel,
    values: &[f32],
) -> bool {
    if values.len() != model.parameter_count() || values.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let mut cursor = 0;
    visit_trainable_parameters(model, &mut |parameter| {
        *parameter = values[cursor];
        cursor += 1;
    });
    clamp_ttt_hidden_state_rates(model);
    if let Some(projectors) = &mut model.media_projectors {
        for value in projectors
            .image
            .iter_mut()
            .chain(&mut projectors.audio)
            .chain(&mut projectors.video)
        {
            *value = value.clamp(
                -MAX_MEDIA_PROJECTOR_ABS_WEIGHT,
                MAX_MEDIA_PROJECTOR_ABS_WEIGHT,
            );
        }
    }
    cursor == values.len()
}

pub(crate) fn trainable_parameter_vector_for_media(
    model: &SeededContextModel,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> Vec<f32> {
    let modalities = modalities_in_input(multimodal_input);
    let mut copy = model.clone();
    let mut values = Vec::with_capacity(model.parameter_count());
    visit_trainable_parameters_with_media(&mut copy, Some(&modalities), &mut |parameter| {
        values.push(*parameter)
    });
    values
}

pub(crate) fn set_trainable_parameter_vector_for_media(
    model: &mut SeededContextModel,
    values: &[f32],
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> bool {
    if values.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let modalities = modalities_in_input(multimodal_input);
    let mut cursor = 0;
    visit_trainable_parameters_with_media(model, Some(&modalities), &mut |parameter| {
        if let Some(value) = values.get(cursor) {
            *parameter = *value;
        }
        cursor += 1;
    });
    if cursor != values.len() {
        return false;
    }
    clamp_ttt_hidden_state_rates(model);
    if let Some(projectors) = &mut model.media_projectors {
        for modality in modalities {
            for value in projectors.matrix_mut(modality) {
                *value = value.clamp(
                    -MAX_MEDIA_PROJECTOR_ABS_WEIGHT,
                    MAX_MEDIA_PROJECTOR_ABS_WEIGHT,
                );
            }
        }
    }
    true
}

fn recurrent_loss_gradient(
    model: &SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> Vec<f32> {
    crate::ttt_e2e::recurrent_loss_gradient(model, example, multimodal_input)
}

fn inner_update_all_parameters(
    model: &mut SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    learning_rate: f32,
) {
    crate::ttt_e2e::apply_inner_update(model, example, multimodal_input, learning_rate);
}

fn mixer_forward_sequence(
    mixer: &DifferentiableRecurrentMixer,
    embeddings: &[Vec<f32>],
) -> (
    Vec<Vec<f32>>,
    Vec<RecurrentLayerForward>,
    Option<SuLoraStackForwardCache>,
) {
    mixer_forward_sequence_with_projection_cache(mixer, embeddings, None)
}

fn mixer_forward_sequence_with_projection_cache(
    mixer: &DifferentiableRecurrentMixer,
    embeddings: &[Vec<f32>],
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
) -> (
    Vec<Vec<f32>>,
    Vec<RecurrentLayerForward>,
    Option<SuLoraStackForwardCache>,
) {
    if embeddings.is_empty() {
        return (vec![vec![0.0; mixer.hidden_dim]], Vec::new(), None);
    }
    let (mixer_outputs, cache) = forward_recurrent_layer(
        mixer.mixer_kind,
        mixer.embedding_dim,
        mixer.hidden_dim,
        &mixer.input_weights,
        &mixer.recurrent_weights,
        mixer.seeded_tanh_projection.as_ref(),
        &mixer.hidden_bias,
        mixer.liv.as_ref(),
        mixer.gated_delta.as_ref(),
        mixer.state_matrix.as_ref(),
        mixer.ttt_hidden_state.as_ref(),
        mixer.rosa.as_ref(),
        mixer.jepa.as_ref(),
        mixer.titans.as_ref(),
        mixer.rma.as_ref(),
        embeddings,
        projection_cache.and_then(|cache| cache.layer(0)),
    );
    // Titans (all modes) and RMA already combine the input into their
    // output (MAL: x + read; MAG: gated x/y mix; MAC: [x; y] projection;
    // RMA: x + Wo·context), and ROSA returns adapted inputs, so none of
    // them take the outer residual — adding it would double-count x.
    let residual = mixer.embedding_dim == mixer.hidden_dim
        && !matches!(
            mixer.mixer_kind,
            RunnableMixerKind::Rosa | RunnableMixerKind::Titans | RunnableMixerKind::Rma
        );
    let mut outputs = if residual {
        embeddings
            .iter()
            .zip(&mixer_outputs)
            .map(|(input, output)| input.iter().zip(output).map(|(a, b)| a + b).collect())
            .collect()
    } else {
        mixer_outputs.clone()
    };
    let mut layer_caches = vec![RecurrentLayerForward {
        inputs: embeddings.to_vec(),
        mixer_outputs,
        residual,
        cache,
    }];
    let mut sulora_stack_cache = if mixer.sulora_stack_position == Some(1) {
        Some(apply_sulora_residual(
            mixer
                .sulora_adapter
                .as_ref()
                .expect("validated in-stack SuLoRA"),
            &mut outputs,
            1,
        ))
    } else {
        None
    };
    for (layer_index, layer) in mixer.additional_layers.iter().enumerate() {
        let inputs = outputs;
        let (mixer_outputs, cache) = forward_recurrent_layer(
            layer.mixer_kind,
            layer.input_dim,
            layer.hidden_dim,
            &layer.input_weights,
            &layer.recurrent_weights,
            layer.seeded_tanh_projection.as_ref(),
            &layer.hidden_bias,
            layer.liv.as_ref(),
            layer.gated_delta.as_ref(),
            layer.state_matrix.as_ref(),
            layer.ttt_hidden_state.as_ref(),
            layer.rosa.as_ref(),
            layer.jepa.as_ref(),
            layer.titans.as_ref(),
            layer.rma.as_ref(),
            &inputs,
            projection_cache.and_then(|cache| cache.layer(layer_index + 1)),
        );
        let residual = layer.input_dim == layer.hidden_dim
            && !matches!(
                layer.mixer_kind,
                RunnableMixerKind::Rosa | RunnableMixerKind::Titans | RunnableMixerKind::Rma
            );
        outputs = if residual {
            inputs
                .iter()
                .zip(&mixer_outputs)
                .map(|(input, output)| input.iter().zip(output).map(|(a, b)| a + b).collect())
                .collect()
        } else {
            mixer_outputs.clone()
        };
        layer_caches.push(RecurrentLayerForward {
            inputs,
            mixer_outputs,
            residual,
            cache,
        });
        let after_layer_count = layer_index + 2;
        if mixer.sulora_stack_position == Some(after_layer_count) {
            sulora_stack_cache = Some(apply_sulora_residual(
                mixer
                    .sulora_adapter
                    .as_ref()
                    .expect("validated in-stack SuLoRA"),
                &mut outputs,
                after_layer_count,
            ));
        }
    }
    let mut states = Vec::with_capacity(outputs.len() + 1);
    states.push(vec![0.0; mixer.hidden_dim]);
    states.extend(outputs);
    (states, layer_caches, sulora_stack_cache)
}

fn apply_sulora_residual(
    adapter: &SuLoraAdapter,
    states: &mut [Vec<f32>],
    after_layer_count: usize,
) -> SuLoraStackForwardCache {
    let inputs = states.to_vec();
    let (deltas, cache) = adapter
        .forward(&inputs)
        .expect("validated in-stack SuLoRA sequence");
    for (state, delta) in states.iter_mut().zip(deltas) {
        for (value, residual) in state.iter_mut().zip(delta) {
            *value += residual;
        }
    }
    SuLoraStackForwardCache {
        after_layer_count,
        inputs,
        cache,
    }
}

#[allow(clippy::too_many_arguments)] // Layer tensors are kept explicit to mirror the checkpoint schema.
fn forward_recurrent_layer(
    mixer_kind: RunnableMixerKind,
    input_dim: usize,
    hidden_dim: usize,
    input_weights: &[f32],
    recurrent_weights: &[f32],
    seeded_tanh_projection: Option<&SeededTanhRnnProjection>,
    hidden_bias: &[f32],
    liv: Option<&LivConvolutionMixer>,
    gated_delta: Option<&GatedDeltaMixer>,
    state_matrix: Option<&StateMatrixMixer>,
    ttt_hidden_state: Option<&TttHiddenStateMixer>,
    rosa: Option<&RosaInspiredAdapter>,
    jepa: Option<&StatePredictor>,
    titans: Option<&TitansMemory>,
    rma: Option<&RmaMixer>,
    inputs: &[Vec<f32>],
    inference_projection_cache: Option<&MaterializedTanhRnnProjection>,
) -> (Vec<Vec<f32>>, RecurrentLayerCache) {
    match mixer_kind {
        RunnableMixerKind::TanhRnn => {
            let retained_projection = if inference_projection_cache.is_some() {
                None
            } else {
                seeded_tanh_projection
                    .map(|projection| projection.materialize_weights(input_dim, hidden_dim))
            };
            let projection_weights = inference_projection_cache.or(retained_projection.as_ref());
            let input_weights_for_forward =
                projection_weights.map_or(input_weights, |cache| cache.input_weights.as_slice());
            let recurrent_weights_for_forward = projection_weights
                .map_or(recurrent_weights, |cache| {
                    cache.recurrent_weights.as_slice()
                });
            let mut outputs: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
            for input in inputs {
                let previous = outputs
                    .last()
                    .cloned()
                    .unwrap_or_else(|| vec![0.0; hidden_dim]);
                outputs.push(tanh_recurrent_step(
                    input_dim,
                    hidden_dim,
                    input_weights_for_forward,
                    recurrent_weights_for_forward,
                    hidden_bias,
                    &previous,
                    input,
                ));
            }
            (outputs, RecurrentLayerCache::TanhRnn(retained_projection))
        }
        RunnableMixerKind::LivConvolution => {
            let (outputs, cache) = liv_forward(
                liv.expect("validated LIV convolution parameters required"),
                input_dim,
                hidden_dim,
                inputs,
            );
            (outputs, RecurrentLayerCache::Liv(cache))
        }
        RunnableMixerKind::GatedDeltaNet => {
            let (outputs, cache) = gated_delta
                .expect("validated Gated DeltaNet parameters required")
                .forward(inputs)
                .expect("validated Gated DeltaNet forward inputs required");
            (outputs, RecurrentLayerCache::GatedDelta(cache))
        }
        RunnableMixerKind::StateMatrix => {
            let (outputs, cache) = state_matrix
                .expect("validated State Matrix parameters required")
                .forward(inputs)
                .expect("validated State Matrix forward inputs required");
            (outputs, RecurrentLayerCache::StateMatrix(cache))
        }
        RunnableMixerKind::TttE2eHiddenState => {
            let (outputs, cache) = ttt_hidden_state
                .expect("TTT-E2E Hidden State parameters required")
                .forward(inputs);
            (outputs, RecurrentLayerCache::TttHiddenState(cache))
        }
        RunnableMixerKind::JepaPredictor => {
            let predictor = jepa.expect("JEPA predictor parameters required");
            let mut outputs = Vec::with_capacity(inputs.len());
            let mut steps = Vec::with_capacity(inputs.len());
            let mut previous = vec![0.0; predictor.state_dim];
            let joined_dim = predictor.state_dim + predictor.input_dim;
            for input in inputs {
                let mut hidden = vec![0.0; predictor.hid];
                for unit in 0..predictor.hid {
                    let mut activation = predictor.b1[unit];
                    for (dimension, value) in previous.iter().copied().enumerate() {
                        activation += predictor.w1[unit * joined_dim + dimension] * value;
                    }
                    for (dimension, value) in input.iter().copied().enumerate() {
                        activation += predictor.w1
                            [unit * joined_dim + predictor.state_dim + dimension]
                            * value;
                    }
                    hidden[unit] = activation.tanh();
                }
                let mut output = predictor.b2.clone();
                for (dimension, value) in output.iter_mut().enumerate() {
                    for unit in 0..predictor.hid {
                        *value += predictor.w2[dimension * predictor.hid + unit] * hidden[unit];
                    }
                }
                steps.push(JepaStepCache {
                    previous_state: previous,
                    hidden,
                });
                previous = output.clone();
                outputs.push(output);
            }
            (
                outputs,
                RecurrentLayerCache::Jepa(JepaForwardCache { steps }),
            )
        }
        RunnableMixerKind::Titans => {
            let (outputs, cache) = titans
                .expect("validated Titans parameters required")
                .forward_sequence(inputs);
            (outputs, RecurrentLayerCache::Titans(cache))
        }
        RunnableMixerKind::Rma => {
            let (outputs, cache) = rma
                .expect("validated RMA parameters required")
                .forward_sequence(inputs);
            (outputs, RecurrentLayerCache::Rma(cache))
        }
        RunnableMixerKind::Rosa => {
            let adapter = rosa.expect("ROSA recurrence parameters required");
            let input_start = inputs.len().saturating_sub(MAX_ROSA_SEQUENCE_STEPS);
            let mut outputs = inputs.to_vec();
            let (adapted, cache) = adapter
                .forward(&inputs[input_start..])
                .expect("validated bounded ROSA recurrence sequence");
            outputs[input_start..].clone_from_slice(&adapted);
            (outputs, RecurrentLayerCache::Rosa { input_start, cache })
        }
    }
}

fn softmax_in_place(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for value in logits.iter_mut() {
        *value = (*value - max).exp();
        total += *value;
    }
    for value in logits {
        *value /= total;
    }
}

fn recurrent_probabilities_with_projection_row_block_for_context(
    model: &SeededContextModel,
    context_ids: &[usize],
    projection_row_block: usize,
) -> Result<Vec<f32>, String> {
    validate_model(model)?;
    if model.recurrent.is_none() {
        return Err("Projection row-block inference requires a recurrent model.".into());
    }
    let adapted_storage = model
        .ttt_e2e
        .then(|| ttt_adapt_model_for_context(model, context_ids, None));
    let adapted = adapted_storage.as_ref().unwrap_or(model);
    let mixer = adapted
        .recurrent
        .as_ref()
        .ok_or_else(|| "Projection row-block inference requires a recurrent model.".to_string())?;
    let embeddings = context_ids
        .iter()
        .map(|token| {
            let start = token * mixer.embedding_dim;
            mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
        })
        .collect::<Vec<_>>();
    let context_id = context_bucket(
        context_ids,
        adapted.context_length,
        adapted.context_buckets,
        adapted.vocabulary.len(),
    );
    let example = RecurrentExample {
        context_ids: context_ids.to_vec(),
        context_bucket: context_id,
        target: 0,
    };
    let mut probabilities = recurrent_forward_with_projection_cache_and_readout_row_block(
        adapted,
        &example,
        &embeddings,
        None,
        None,
        Some(projection_row_block.max(1)),
    )
    .logits;
    softmax_in_place(&mut probabilities);
    if probabilities.iter().any(|p| !p.is_finite()) {
        return Err("Procedural model produced an invalid probability distribution.".into());
    }
    Ok(probabilities)
}

fn recurrent_probabilities(model: &SeededContextModel, context_ids: &[usize]) -> Vec<f32> {
    // The common non-TTT path is immutable; avoid cloning all tensors on every generated token.
    if !model.ttt_e2e {
        return recurrent_base_probabilities(model, context_ids);
    }
    let adapted = ttt_adapt_model_for_context(model, context_ids, None);
    recurrent_base_probabilities(&adapted, context_ids)
}

fn tanh_recurrent_step(
    embedding_dim: usize,
    hidden_dim: usize,
    input_weights: &[f32],
    recurrent_weights: &[f32],
    hidden_bias: &[f32],
    previous: &[f32],
    embedding: &[f32],
) -> Vec<f32> {
    debug_assert_eq!(embedding.len(), embedding_dim);
    debug_assert_eq!(previous.len(), hidden_dim);
    let mut hidden = vec![0.0; hidden_dim];
    for (unit, activation) in hidden.iter_mut().enumerate() {
        let mut value = hidden_bias[unit];
        for (dimension, input) in embedding.iter().copied().enumerate() {
            value += input_weights[unit * embedding_dim + dimension] * input;
        }
        for (dimension, previous_activation) in previous.iter().copied().enumerate() {
            value += recurrent_weights[unit * hidden_dim + dimension] * previous_activation;
        }
        *activation = value.tanh();
    }
    hidden
}

/// Regenerate compact projection scalars at each multiply instead of retaining dense matrices.
/// This trades repeated counter-PRNG and low-rank-factor work for lower transient projection memory.
fn tanh_recurrent_step_with_regenerated_projection(
    projection: &SeededTanhRnnProjection,
    input_dim: usize,
    hidden_dim: usize,
    hidden_bias: &[f32],
    previous: &[f32],
    input: &[f32],
) -> Vec<f32> {
    debug_assert_eq!(input.len(), input_dim);
    debug_assert_eq!(previous.len(), hidden_dim);
    let mut hidden = vec![0.0; hidden_dim];
    for (unit, activation) in hidden.iter_mut().enumerate() {
        let mut value = hidden_bias[unit];
        for (dimension, input_value) in input.iter().copied().enumerate() {
            value += projection.input_weight(unit, dimension, input_dim) * input_value;
        }
        for (dimension, previous_activation) in previous.iter().copied().enumerate() {
            value += projection.recurrent_weight(unit, dimension, hidden_dim) * previous_activation;
        }
        *activation = value.tanh();
    }
    hidden
}

fn recurrent_probabilities_with_multimodal(
    model: &SeededContextModel,
    context_ids: &[usize],
    multimodal_input: &ProjectedMultimodalInput,
) -> Vec<f32> {
    recurrent_probabilities_with_multimodal_and_projection_cache(
        model,
        context_ids,
        multimodal_input,
        None,
    )
}

fn recurrent_probabilities_with_multimodal_and_projection_cache(
    model: &SeededContextModel,
    context_ids: &[usize],
    multimodal_input: &ProjectedMultimodalInput,
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
) -> Vec<f32> {
    let context_id = context_bucket(
        context_ids,
        model.context_length,
        model.context_buckets,
        model.vocabulary.len(),
    );
    let example = RecurrentExample {
        context_ids: context_ids.to_vec(),
        context_bucket: context_id,
        target: 0,
    };
    let adapted_storage = model
        .ttt_e2e
        .then(|| ttt_adapt_model_for_context(model, context_ids, Some(multimodal_input)));
    let adapted = adapted_storage.as_ref().unwrap_or(model);
    let adapted_mixer = adapted
        .recurrent
        .as_ref()
        .expect("image conditioning requires recurrent parameters");
    let embeddings = mixer_multimodal_inputs(
        adapted_mixer,
        adapted.media_projectors.as_ref(),
        context_ids,
        multimodal_input,
    );
    let mut logits = if model.ttt_e2e {
        recurrent_forward_with_embeddings(adapted, &example, &embeddings, None).logits
    } else {
        recurrent_forward_with_projection_cache(
            adapted,
            &example,
            &embeddings,
            None,
            projection_cache,
        )
        .logits
    };
    softmax_in_place(&mut logits);
    logits
}

fn mixer_multimodal_inputs(
    mixer: &DifferentiableRecurrentMixer,
    projectors: Option<&TrainableMediaProjectors>,
    context_ids: &[usize],
    multimodal_input: &ProjectedMultimodalInput,
) -> Vec<Vec<f32>> {
    let multimodal_embeddings = multimodal_input
        .tokens
        .iter()
        .map(|token| {
            projectors.map_or_else(
                || token.embedding.clone(),
                |projectors| projectors.transform(token.modality, &token.embedding),
            )
        })
        .collect::<Vec<_>>();
    let text_embeddings = context_ids
        .iter()
        .map(|token| {
            let start = token * mixer.embedding_dim;
            mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
        })
        .collect::<Vec<_>>();
    if matches!(
        mixer.mixer_kind,
        RunnableMixerKind::TanhRnn
            | RunnableMixerKind::GatedDeltaNet
            | RunnableMixerKind::StateMatrix
            | RunnableMixerKind::TttE2eHiddenState
            | RunnableMixerKind::Rosa
            | RunnableMixerKind::JepaPredictor
            | RunnableMixerKind::Titans
            | RunnableMixerKind::Rma
    ) || multimodal_embeddings.is_empty()
    {
        return multimodal_embeddings
            .iter()
            .cloned()
            .chain(text_embeddings)
            .collect();
    }

    // A three-tap local mixer cannot retain a long patch stream through following text tokens.
    // Pool to the shared width, scale to the character-embedding initialization range, and
    // broadcast the untrained condition into each text vector; this remains a heuristic.
    let mut summary = vec![0.0; mixer.embedding_dim];
    let scale = LIV_MEDIA_SUMMARY_SCALE / multimodal_embeddings.len() as f32;
    for embedding in multimodal_embeddings {
        for (sum, value) in summary.iter_mut().zip(embedding) {
            *sum += value * scale;
        }
    }
    if text_embeddings.is_empty() {
        vec![summary]
    } else {
        text_embeddings
            .into_iter()
            .map(|mut text| {
                for (value, condition) in text.iter_mut().zip(&summary) {
                    *value += condition;
                }
                text
            })
            .collect()
    }
}

fn train_recurrent_one(
    model: &mut SeededContextModel,
    example: &RecurrentExample,
    learning_rate: f32,
) {
    if model.ttt_e2e {
        train_recurrent_ttt_episode(model, example, learning_rate, None);
    } else {
        train_recurrent_one_raw(model, example, learning_rate, None);
    }
}

fn train_recurrent_one_raw(
    model: &mut SeededContextModel,
    example: &RecurrentExample,
    learning_rate: f32,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) {
    let mixer = model
        .recurrent
        .as_ref()
        .expect("recurrent parameters required");
    let embeddings = multimodal_input.map_or_else(
        || {
            example
                .context_ids
                .iter()
                .map(|token| {
                    let start = token * mixer.embedding_dim;
                    mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
                })
                .collect::<Vec<_>>()
        },
        |media| {
            mixer_multimodal_inputs(
                mixer,
                model.media_projectors.as_ref(),
                &example.context_ids,
                media,
            )
        },
    );
    let forward = recurrent_forward_with_embeddings(model, example, &embeddings, None);
    let mut errors = forward.logits;
    softmax_in_place(&mut errors);
    errors[example.target] -= 1.0;
    let (ed, hd, pooled_media) = {
        let mixer = model
            .recurrent
            .as_ref()
            .expect("recurrent parameters required");
        (
            mixer.embedding_dim,
            mixer.hidden_dim,
            !matches!(
                mixer.mixer_kind,
                RunnableMixerKind::TanhRnn
                    | RunnableMixerKind::GatedDeltaNet
                    | RunnableMixerKind::StateMatrix
                    | RunnableMixerKind::TttE2eHiddenState
                    | RunnableMixerKind::Rosa
                    | RunnableMixerKind::JepaPredictor
                    | RunnableMixerKind::Titans
                    | RunnableMixerKind::Rma
            ),
        )
    };
    let normalization = (hd as f32).sqrt().recip();
    let row = example.context_bucket * model.rank;
    let readout_hidden = &forward.readout_hidden;
    let features = (0..model.rank)
        .map(|basis| {
            readout_hidden
                .iter()
                .enumerate()
                .map(|(unit, activation)| {
                    activation
                        * generated_trit(model.seed ^ RNN_PROJECTION_SEED_SALT, unit, basis, 0)
                            as f32
                        * normalization
                })
                .sum::<f32>()
        })
        .collect::<Vec<_>>();
    let mut d_features = vec![0.0; model.rank];
    for (output, error) in errors.iter().copied().enumerate() {
        model.bias[output] -= learning_rate * error.clamp(-5.0, 5.0);
        for (basis, d_feature) in d_features.iter_mut().enumerate() {
            let trit = generated_trit(model.seed, example.context_bucket, output, basis) as f32;
            let index = row + basis;
            *d_feature += error * model.coefficients[index] * trit;
        }
    }
    for (output, error) in errors.iter().copied().enumerate() {
        for (basis, feature) in features.iter().copied().enumerate() {
            let trit = generated_trit(model.seed, example.context_bucket, output, basis) as f32;
            let index = row + basis;
            model.coefficients[index] -= learning_rate * (error * feature * trit).clamp(-5.0, 5.0);
        }
    }
    let mut d_hidden = vec![0.0; hd];
    for (unit, gradient) in d_hidden.iter_mut().enumerate() {
        for (basis, d_feature) in d_features.iter().copied().enumerate() {
            *gradient += d_feature
                * generated_trit(model.seed ^ RNN_PROJECTION_SEED_SALT, unit, basis, 0) as f32
                * normalization;
        }
    }
    let mixer = model
        .recurrent
        .as_mut()
        .expect("recurrent parameters required");
    let sequence_length = forward.hidden_states.len().saturating_sub(1);
    let mut output_gradients = vec![vec![0.0; hd]; sequence_length];
    if let Some(last) = output_gradients.last_mut() {
        last.clone_from(&d_hidden);
    }
    let mut adapter_gradients = Vec::with_capacity(forward.adapter_caches.len() + 1);
    for cache in forward.adapter_caches.iter().rev() {
        match cache {
            PostStackForwardCache::SeededLegacy { input, features } => {
                let adapter = mixer
                    .adapter
                    .as_ref()
                    .expect("forward cache requires the legacy adapter");
                let gradients = adapter.backward(
                    input,
                    features,
                    output_gradients
                        .last()
                        .expect("adapter sequence is non-empty"),
                );
                for (gradient, adapter_gradient) in output_gradients
                    .last_mut()
                    .unwrap()
                    .iter_mut()
                    .zip(&gradients.input)
                {
                    *gradient += adapter_gradient;
                }
                adapter_gradients.push(PostStackGradients::SeededLegacy(gradients));
            }
            PostStackForwardCache::Rosa { input_start, cache } => {
                let adapter = mixer
                    .rosa_adapter
                    .as_ref()
                    .expect("forward cache requires the ROSA adapter");
                let window_end = input_start + cache.inputs.len();
                let gradients =
                    adapter.backward(cache, &output_gradients[*input_start..window_end]);
                output_gradients[*input_start..window_end].clone_from_slice(&gradients.input);
                adapter_gradients.push(PostStackGradients::Rosa(gradients));
            }
            PostStackForwardCache::MosLora { input, cache } => {
                let adapter = mixer
                    .moslora_adapter
                    .as_ref()
                    .expect("forward cache requires the MoSLoRA adapter");
                let gradients = adapter.backward(
                    input,
                    cache,
                    output_gradients
                        .last()
                        .expect("adapter sequence is non-empty"),
                );
                for (gradient, adapter_gradient) in output_gradients
                    .last_mut()
                    .unwrap()
                    .iter_mut()
                    .zip(&gradients.input)
                {
                    *gradient += adapter_gradient;
                }
                adapter_gradients.push(PostStackGradients::MosLora(gradients));
            }
            PostStackForwardCache::SuLora { inputs, cache } => {
                let adapter = mixer
                    .sulora_adapter
                    .as_ref()
                    .expect("forward cache requires the SuLoRA adapter");
                let gradients = adapter
                    .backward(inputs, cache, &output_gradients)
                    .expect("validated SuLoRA training cache and gradients");
                for (gradient_row, adapter_row) in
                    output_gradients.iter_mut().zip(&gradients.inputs)
                {
                    for (gradient, adapter_gradient) in gradient_row.iter_mut().zip(adapter_row) {
                        *gradient += adapter_gradient;
                    }
                }
                adapter_gradients.push(PostStackGradients::SuLora(gradients));
            }
        }
    }
    let mut input_gradients = Vec::new();
    for layer_index in (0..forward.layer_caches.len()).rev() {
        if let Some(stack_cache) = forward
            .sulora_stack_cache
            .as_ref()
            .filter(|cache| cache.after_layer_count == layer_index + 1)
        {
            let adapter = mixer
                .sulora_adapter
                .as_ref()
                .expect("stack cache requires in-stack SuLoRA");
            let gradients = adapter
                .backward(&stack_cache.inputs, &stack_cache.cache, &output_gradients)
                .expect("validated in-stack SuLoRA training cache and gradients");
            for (gradient_row, adapter_row) in output_gradients.iter_mut().zip(&gradients.inputs) {
                for (gradient, adapter_gradient) in gradient_row.iter_mut().zip(adapter_row) {
                    *gradient += adapter_gradient;
                }
            }
            adapter_gradients.push(PostStackGradients::SuLora(gradients));
        }
        let cache = &forward.layer_caches[layer_index];
        let residual_gradients = output_gradients.clone();
        let residual = cache.residual;
        let mut layer_input_gradients = if layer_index == 0 {
            train_recurrent_layer_parameters(
                mixer.mixer_kind,
                mixer.embedding_dim,
                mixer.hidden_dim,
                &mut mixer.input_weights,
                &mut mixer.recurrent_weights,
                &mut mixer.seeded_tanh_projection,
                &mut mixer.hidden_bias,
                &mut mixer.liv,
                &mut mixer.gated_delta,
                &mut mixer.state_matrix,
                &mut mixer.ttt_hidden_state,
                &mut mixer.rosa,
                &mut mixer.jepa,
                &mut mixer.jepa_ema,
                &mut mixer.titans,
                &mut mixer.rma,
                cache,
                &output_gradients,
                learning_rate,
            )
        } else {
            let layer = &mut mixer.additional_layers[layer_index - 1];
            train_recurrent_layer_parameters(
                layer.mixer_kind,
                layer.input_dim,
                layer.hidden_dim,
                &mut layer.input_weights,
                &mut layer.recurrent_weights,
                &mut layer.seeded_tanh_projection,
                &mut layer.hidden_bias,
                &mut layer.liv,
                &mut layer.gated_delta,
                &mut layer.state_matrix,
                &mut layer.ttt_hidden_state,
                &mut layer.rosa,
                &mut layer.jepa,
                &mut layer.jepa_ema,
                &mut layer.titans,
                &mut layer.rma,
                cache,
                &output_gradients,
                learning_rate,
            )
        };
        if residual {
            for (input_gradient, residual_gradient) in
                layer_input_gradients.iter_mut().zip(&residual_gradients)
            {
                for (input, residual) in input_gradient.iter_mut().zip(residual_gradient) {
                    *input += residual;
                }
            }
        }
        input_gradients = layer_input_gradients;
        output_gradients = input_gradients.clone();
    }
    let mut embedding_gradients = vec![0.0; mixer.embeddings.len()];
    let text_gradient_offset = multimodal_input
        .filter(|_| !pooled_media)
        .map_or(0, |media| media.tokens.len());
    for (time, token) in example.context_ids.iter().copied().enumerate() {
        for dimension in 0..ed {
            embedding_gradients[token * ed + dimension] +=
                input_gradients[time + text_gradient_offset][dimension];
        }
    }
    for (parameter, gradient) in mixer.embeddings.iter_mut().zip(embedding_gradients) {
        *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
    }
    for gradients in adapter_gradients {
        match gradients {
            PostStackGradients::SeededLegacy(gradients) => mixer
                .adapter
                .as_mut()
                .expect("legacy adapter remains present")
                .apply_gradients(&gradients, learning_rate),
            PostStackGradients::Rosa(gradients) => mixer
                .rosa_adapter
                .as_mut()
                .expect("ROSA adapter remains present")
                .apply_gradients(&gradients, learning_rate),
            PostStackGradients::MosLora(gradients) => mixer
                .moslora_adapter
                .as_mut()
                .expect("MoSLoRA adapter remains present")
                .apply_gradients(&gradients, learning_rate),
            PostStackGradients::SuLora(gradients) => mixer
                .sulora_adapter
                .as_mut()
                .expect("SuLoRA adapter remains present")
                .apply_gradients(&gradients, learning_rate),
        }
    }
    if let Some(media) = multimodal_input {
        apply_media_projector_gradients(
            model,
            media,
            &input_gradients,
            example.context_ids.len(),
            pooled_media,
            learning_rate,
        );
    }
}

fn apply_media_projector_gradients(
    model: &mut SeededContextModel,
    media: &ProjectedMultimodalInput,
    input_gradients: &[Vec<f32>],
    text_count: usize,
    pooled_media: bool,
    learning_rate: f32,
) {
    let Some(projectors) = model.media_projectors.as_mut() else {
        return;
    };
    let dim = projectors.embedding_dim;
    let pooled_scale = LIV_MEDIA_SUMMARY_SCALE / media.tokens.len() as f32;
    let mut pooled_gradient = vec![0.0; dim];
    if pooled_media {
        let count = if text_count == 0 {
            input_gradients.len().min(1)
        } else {
            text_count
        };
        for gradient in input_gradients.iter().take(count) {
            for (sum, value) in pooled_gradient.iter_mut().zip(gradient) {
                *sum += value;
            }
        }
    }
    for (token_index, token) in media.tokens.iter().enumerate() {
        let output_gradient = if pooled_media {
            pooled_gradient
                .iter()
                .map(|value| value * pooled_scale)
                .collect::<Vec<_>>()
        } else {
            input_gradients
                .get(token_index)
                .cloned()
                .unwrap_or_else(|| vec![0.0; dim])
        };
        let matrix = projectors.matrix_mut(token.modality);
        for output in 0..dim {
            for input in 0..dim {
                let index = output * dim + input;
                matrix[index] = (matrix[index]
                    - learning_rate
                        * (output_gradient[output] * token.embedding[input]).clamp(-5.0, 5.0))
                .clamp(
                    -MAX_MEDIA_PROJECTOR_ABS_WEIGHT,
                    MAX_MEDIA_PROJECTOR_ABS_WEIGHT,
                );
            }
        }
    }
}

fn recurrent_cross_entropy_loss(
    model: &SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> f32 {
    let mixer = model
        .recurrent
        .as_ref()
        .expect("recurrent parameters required");
    let embeddings = multimodal_input.map_or_else(
        || {
            example
                .context_ids
                .iter()
                .map(|token| {
                    let start = token * mixer.embedding_dim;
                    mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
                })
                .collect::<Vec<_>>()
        },
        |media| {
            mixer_multimodal_inputs(
                mixer,
                model.media_projectors.as_ref(),
                &example.context_ids,
                media,
            )
        },
    );
    let logits = recurrent_forward_with_embeddings(model, example, &embeddings, None).logits;
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_partition = logits
        .iter()
        .map(|value| (value - maximum).exp())
        .sum::<f32>()
        .ln()
        + maximum;
    log_partition - logits[example.target]
}

/// Compute the procedural meta-gradient for the causal sequence objective. Each support token is
/// scored before its update, then the final held-out query is scored after all support updates.
/// The outer gradient is propagated through every clipped inner update with exact HVPs.
fn train_recurrent_ttt_episode(
    model: &mut SeededContextModel,
    query: &RecurrentExample,
    outer_learning_rate: f32,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) {
    let mut trajectory = vec![model.clone()];
    trajectory[0].ttt_e2e = false;
    let support_examples = ttt_support_examples(model, &query.context_ids);

    for support in &support_examples {
        let mut next = trajectory.last().expect("initial model exists").clone();
        inner_update_all_parameters(
            &mut next,
            support,
            multimodal_input,
            crate::ttt_e2e::INNER_LEARNING_RATE,
        );
        trajectory.push(next);
    }

    let adapted = trajectory.last().expect("adaptation trajectory exists");
    let outer_loss_count = (support_examples.len() + 1) as f32;
    let mut outer_gradient = recurrent_loss_gradient(adapted, query, multimodal_input)
        .into_iter()
        .map(|gradient| gradient / outer_loss_count)
        .collect::<Vec<_>>();
    for index in (0..support_examples.len()).rev() {
        let hessian_vector_product = crate::ttt_e2e::exact_clipped_inner_pullback(
            &trajectory[index],
            &support_examples[index],
            multimodal_input,
            &outer_gradient,
        );
        for (gradient, hessian_vector_product) in
            outer_gradient.iter_mut().zip(hessian_vector_product)
        {
            *gradient -= crate::ttt_e2e::INNER_LEARNING_RATE * hessian_vector_product;
        }

        // Equation (3) of TTT-E2E scores each causal token with the weights from before that
        // token's inner update. Add this token's direct outer-loss derivative after propagating
        // later losses through the current update. The query target is excluded from support.
        let direct_gradient = recurrent_loss_gradient(
            &trajectory[index],
            &support_examples[index],
            multimodal_input,
        );
        for (gradient, direct) in outer_gradient.iter_mut().zip(direct_gradient) {
            *gradient += direct / outer_loss_count;
        }
    }

    let initial_parameters = trainable_parameter_vector_for_media(model, multimodal_input);
    let updated_parameters = initial_parameters
        .iter()
        .zip(outer_gradient)
        .map(|(parameter, gradient)| parameter - outer_learning_rate * gradient.clamp(-5.0, 5.0))
        .collect::<Vec<_>>();
    let valid =
        set_trainable_parameter_vector_for_media(model, &updated_parameters, multimodal_input);
    debug_assert!(
        valid,
        "outer meta-update must preserve model parameter shape"
    );
}

/// Auxiliary JEPA loss and its exact gradient w.r.t. the online outputs.
///
/// Loss = `JEPA_AUXILIARY_LOSS_WEIGHT * mean_{t<T-1} MSE(o_t, sg(ema_{t+1}))`
///      + `JEPA_SIGREG_LOSS_WEIGHT * SIGReg(o_0..o_{T-1})`
/// where `ema` outputs come from running the EMA target predictor over the
/// same inputs with its own previous-state chain (stop-gradient: no
/// gradient flows into the EMA copy or into the target), and SIGReg is the
/// random-projection moment penalty of `crate::jepa::sigreg_penalty`
/// (mean^2 + (std-1)^2 per unit-norm projection, averaged). The returned
/// gradients are d(loss)/d(o_t) for every step.
fn jepa_auxiliary_output_gradients(
    predictor: &StatePredictor,
    ema: &StatePredictor,
    inputs: &[Vec<f32>],
    online_outputs: &[Vec<f32>],
) -> (f32, Vec<Vec<f32>>) {
    let steps = online_outputs.len();
    let dim = predictor.state_dim;
    let mut gradients = vec![vec![0.0; dim]; steps];
    if steps == 0 || dim == 0 {
        return (0.0, gradients);
    }
    // EMA target chain over the same inputs.
    let mut ema_outputs = Vec::with_capacity(steps);
    let mut previous = vec![0.0; ema.state_dim];
    for input in inputs {
        let output = ema.predict(&previous, input);
        previous = output.clone();
        ema_outputs.push(output);
    }
    let mut loss = 0.0f32;
    if steps > 1 {
        let pairs = (steps - 1) as f32;
        let scale = JEPA_AUXILIARY_LOSS_WEIGHT * 2.0 / (dim as f32 * pairs);
        for time in 0..steps - 1 {
            for state in 0..dim {
                let difference = online_outputs[time][state] - ema_outputs[time + 1][state];
                loss += JEPA_AUXILIARY_LOSS_WEIGHT * difference * difference / (dim as f32 * pairs);
                gradients[time][state] += scale * difference;
            }
        }
    }
    // SIGReg moment penalty + exact gradient (same projections as
    // crate::jepa::sigreg_penalty with JEPA_SIGREG_SEED).
    let flat: Vec<f32> = online_outputs.iter().flatten().copied().collect();
    let (penalty, _code_std) =
        crate::jepa::sigreg_penalty(&flat, steps, dim, JEPA_SIGREG_PROJECTIONS, JEPA_SIGREG_SEED);
    loss += JEPA_SIGREG_LOSS_WEIGHT * penalty as f32;
    if steps > 1 {
        let mut rng = crate::jepa::Rng::new(JEPA_SIGREG_SEED);
        let weight = JEPA_SIGREG_LOSS_WEIGHT / JEPA_SIGREG_PROJECTIONS as f32;
        for _ in 0..JEPA_SIGREG_PROJECTIONS {
            let projection: Vec<f32> = (0..dim).map(|_| rng.gauss()).collect();
            let norm = projection
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt()
                .max(1e-9);
            let unit: Vec<f32> = projection.iter().map(|value| value / norm).collect();
            let values: Vec<f32> = online_outputs
                .iter()
                .map(|output| {
                    output
                        .iter()
                        .zip(&unit)
                        .map(|(value, coefficient)| value * coefficient)
                        .sum()
                })
                .collect();
            let mean = values.iter().sum::<f32>() / steps as f32;
            let variance = values
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f32>()
                / steps as f32;
            let std = variance.sqrt().max(1e-9);
            for (time, value) in values.iter().enumerate() {
                let d_penalty_d_value = 2.0 * mean / steps as f32
                    + 2.0 * (std - 1.0) * (value - mean) / (steps as f32 * std);
                for state in 0..dim {
                    gradients[time][state] += weight * d_penalty_d_value * unit[state];
                }
            }
        }
    }
    (loss, gradients)
}

#[allow(clippy::too_many_arguments)] // This manual BPTT boundary receives one layer's independent tensors.
fn train_recurrent_layer_parameters(
    mixer_kind: RunnableMixerKind,
    input_dim: usize,
    hidden_dim: usize,
    input_weights: &mut [f32],
    recurrent_weights: &mut [f32],
    seeded_tanh_projection: &mut Option<SeededTanhRnnProjection>,
    hidden_bias: &mut [f32],
    liv: &mut Option<LivConvolutionMixer>,
    gated_delta: &mut Option<GatedDeltaMixer>,
    state_matrix: &mut Option<StateMatrixMixer>,
    ttt_hidden_state: &mut Option<TttHiddenStateMixer>,
    rosa: &mut Option<RosaInspiredAdapter>,
    jepa: &mut Option<StatePredictor>,
    jepa_ema: &mut Option<StatePredictor>,
    titans: &mut Option<TitansMemory>,
    rma: &mut Option<RmaMixer>,
    forward: &RecurrentLayerForward,
    output_gradients: &[Vec<f32>],
    learning_rate: f32,
) -> Vec<Vec<f32>> {
    match (&forward.cache, mixer_kind) {
        (RecurrentLayerCache::TanhRnn(cached_projection), RunnableMixerKind::TanhRnn) => {
            let input_projection_weights = cached_projection
                .as_ref()
                .map_or(&*input_weights, |cache| cache.input_weights.as_slice());
            let recurrent_projection_weights = cached_projection
                .as_ref()
                .map_or(&*recurrent_weights, |cache| {
                    cache.recurrent_weights.as_slice()
                });
            let mut input_gradients = vec![vec![0.0; input_dim]; forward.inputs.len()];
            let mut input_weight_gradients = vec![0.0; input_weights.len()];
            let mut recurrent_weight_gradients = vec![0.0; recurrent_weights.len()];
            let mut bias_gradients = vec![0.0; hidden_bias.len()];
            let projection = seeded_tanh_projection.as_ref();
            let mut input_left_gradients = projection.map_or_else(Vec::new, |projection| {
                vec![0.0; projection.input_left.len()]
            });
            let mut input_right_gradients = projection.map_or_else(Vec::new, |projection| {
                vec![0.0; projection.input_right.len()]
            });
            let mut recurrent_left_gradients = projection.map_or_else(Vec::new, |projection| {
                vec![0.0; projection.recurrent_left.len()]
            });
            let mut recurrent_right_gradients = projection.map_or_else(Vec::new, |projection| {
                vec![0.0; projection.recurrent_right.len()]
            });
            let mut next_state_gradient = vec![0.0; hidden_dim];
            for time in (0..forward.inputs.len()).rev() {
                let current = &forward.mixer_outputs[time];
                let previous = if time == 0 {
                    vec![0.0; hidden_dim]
                } else {
                    forward.mixer_outputs[time - 1].clone()
                };
                let mut previous_gradient = vec![0.0; hidden_dim];
                for unit in 0..hidden_dim {
                    let total_output_gradient =
                        output_gradients[time][unit] + next_state_gradient[unit];
                    let preactivation_gradient =
                        total_output_gradient * (1.0 - current[unit] * current[unit]);
                    bias_gradients[unit] += preactivation_gradient;
                    for (dimension, input_gradient) in input_gradients[time].iter_mut().enumerate()
                    {
                        let index = unit * input_dim + dimension;
                        let weight = input_projection_weights[index];
                        let weight_gradient =
                            preactivation_gradient * forward.inputs[time][dimension];
                        *input_gradient += weight * preactivation_gradient;
                        if let Some(projection) = projection {
                            for rank in 0..projection.residual_rank {
                                let left_index = unit * projection.residual_rank + rank;
                                let right_index = rank * input_dim + dimension;
                                input_left_gradients[left_index] +=
                                    weight_gradient * projection.input_right[right_index];
                                input_right_gradients[right_index] +=
                                    weight_gradient * projection.input_left[left_index];
                            }
                        } else {
                            input_weight_gradients[index] += weight_gradient;
                        }
                    }
                    for dimension in 0..hidden_dim {
                        let index = unit * hidden_dim + dimension;
                        let weight = recurrent_projection_weights[index];
                        let weight_gradient = preactivation_gradient * previous[dimension];
                        previous_gradient[dimension] += weight * preactivation_gradient;
                        if let Some(projection) = projection {
                            for rank in 0..projection.residual_rank {
                                let left_index = unit * projection.residual_rank + rank;
                                let right_index = rank * hidden_dim + dimension;
                                recurrent_left_gradients[left_index] +=
                                    weight_gradient * projection.recurrent_right[right_index];
                                recurrent_right_gradients[right_index] +=
                                    weight_gradient * projection.recurrent_left[left_index];
                            }
                        } else {
                            recurrent_weight_gradients[index] += weight_gradient;
                        }
                    }
                }
                next_state_gradient = previous_gradient;
            }
            for (parameter, gradient) in input_weights.iter_mut().zip(input_weight_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            for (parameter, gradient) in
                recurrent_weights.iter_mut().zip(recurrent_weight_gradients)
            {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            if let Some(projection) = seeded_tanh_projection.as_mut() {
                for (parameter, gradient) in
                    projection.input_left.iter_mut().zip(input_left_gradients)
                {
                    *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
                }
                for (parameter, gradient) in
                    projection.input_right.iter_mut().zip(input_right_gradients)
                {
                    *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
                }
                for (parameter, gradient) in projection
                    .recurrent_left
                    .iter_mut()
                    .zip(recurrent_left_gradients)
                {
                    *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
                }
                for (parameter, gradient) in projection
                    .recurrent_right
                    .iter_mut()
                    .zip(recurrent_right_gradients)
                {
                    *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
                }
            }
            for (parameter, gradient) in hidden_bias.iter_mut().zip(bias_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            input_gradients
        }
        (RecurrentLayerCache::Liv(cache), RunnableMixerKind::LivConvolution) => {
            let gradients = liv_backward_sequence(
                liv.as_ref().expect("LIV parameters remain present"),
                input_dim,
                hidden_dim,
                cache,
                output_gradients,
            );
            let layer = liv.as_mut().expect("LIV parameters remain present");
            for (parameter, gradient) in layer
                .input_projection
                .iter_mut()
                .zip(gradients.input_projection)
            {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            for (parameter, gradient) in layer
                .convolution_weights
                .iter_mut()
                .zip(gradients.convolution_weights)
            {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            for (parameter, gradient) in layer
                .output_projection
                .iter_mut()
                .zip(gradients.output_projection)
            {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            gradients.embeddings
        }
        (RecurrentLayerCache::GatedDelta(cache), RunnableMixerKind::GatedDeltaNet) => {
            let gradients = gated_delta
                .as_ref()
                .expect("Gated DeltaNet cache requires learned projections")
                .backward(cache, output_gradients)
                .expect("validated Gated DeltaNet cache and gradients");
            gated_delta
                .as_mut()
                .expect("Gated DeltaNet parameters remain present")
                .apply_gradients(&gradients, learning_rate);
            gradients.inputs
        }
        (RecurrentLayerCache::StateMatrix(cache), RunnableMixerKind::StateMatrix) => {
            let gradients = state_matrix
                .as_ref()
                .expect("State Matrix cache requires matrix-state parameters")
                .backward(cache, output_gradients)
                .expect("validated State Matrix cache and gradients");
            state_matrix
                .as_mut()
                .expect("State Matrix parameters remain present")
                .apply_gradients(&gradients, learning_rate);
            gradients.inputs
        }
        (RecurrentLayerCache::TttHiddenState(cache), RunnableMixerKind::TttE2eHiddenState) => {
            let gradients = ttt_hidden_state
                .as_ref()
                .expect("TTT-E2E Hidden State cache requires recurrence parameters")
                .backward(cache, output_gradients);
            ttt_hidden_state
                .as_mut()
                .expect("TTT-E2E Hidden State parameters remain present")
                .apply_gradients(&gradients, learning_rate);
            gradients.inputs
        }
        (RecurrentLayerCache::Jepa(cache), RunnableMixerKind::JepaPredictor) => {
            // Auxiliary JEPA objective (ordinary BPTT only): online output
            // o_t is pulled toward the stop-gradient EMA predictor's
            // next-step output, plus a SIGReg moment penalty on the online
            // outputs. Its gradient is added to the per-step output
            // gradients before the BPTT sweep; the EMA copy is updated
            // toward the online predictor after the optimizer step below.
            if jepa_ema.is_none() {
                *jepa_ema = jepa.clone();
            }
            let auxiliary_gradients = {
                let predictor = jepa
                    .as_ref()
                    .expect("JEPA forward cache requires predictor parameters");
                let ema = jepa_ema
                    .as_ref()
                    .expect("JEPA EMA target initialized above");
                jepa_auxiliary_output_gradients(
                    predictor,
                    ema,
                    &forward.inputs,
                    &forward.mixer_outputs,
                )
                .1
            };
            let predictor = jepa
                .as_mut()
                .expect("JEPA forward cache requires predictor parameters");
            let joined_dim = predictor.state_dim + predictor.input_dim;
            let mut input_gradients = vec![vec![0.0; input_dim]; cache.steps.len()];
            let mut w1_gradients = vec![0.0; predictor.w1.len()];
            let mut b1_gradients = vec![0.0; predictor.b1.len()];
            let mut w2_gradients = vec![0.0; predictor.w2.len()];
            let mut b2_gradients = vec![0.0; predictor.b2.len()];
            let mut next_state_gradient = vec![0.0; hidden_dim];
            for time in (0..cache.steps.len()).rev() {
                let step = &cache.steps[time];
                let mut previous_gradient = vec![0.0; hidden_dim];
                let mut hidden_gradient = vec![0.0; predictor.hid];
                for state in 0..hidden_dim {
                    let total_gradient = output_gradients[time][state]
                        + auxiliary_gradients[time][state]
                        + next_state_gradient[state];
                    b2_gradients[state] += total_gradient;
                    for unit in 0..predictor.hid {
                        let index = state * predictor.hid + unit;
                        w2_gradients[index] += total_gradient * step.hidden[unit];
                        hidden_gradient[unit] += predictor.w2[index] * total_gradient;
                    }
                }
                for unit in 0..predictor.hid {
                    let preactivation_gradient =
                        hidden_gradient[unit] * (1.0 - step.hidden[unit] * step.hidden[unit]);
                    b1_gradients[unit] += preactivation_gradient;
                    for state in 0..hidden_dim {
                        let index = unit * joined_dim + state;
                        w1_gradients[index] += preactivation_gradient * step.previous_state[state];
                        previous_gradient[state] += predictor.w1[index] * preactivation_gradient;
                    }
                    for dimension in 0..input_dim {
                        let index = unit * joined_dim + hidden_dim + dimension;
                        w1_gradients[index] +=
                            preactivation_gradient * forward.inputs[time][dimension];
                        input_gradients[time][dimension] +=
                            predictor.w1[index] * preactivation_gradient;
                    }
                }
                next_state_gradient = previous_gradient;
            }
            for (parameter, gradient) in predictor.w1.iter_mut().zip(w1_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            for (parameter, gradient) in predictor.b1.iter_mut().zip(b1_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            for (parameter, gradient) in predictor.w2.iter_mut().zip(w2_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            for (parameter, gradient) in predictor.b2.iter_mut().zip(b2_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            if let Some(ema) = jepa_ema.as_mut() {
                crate::jepa::ema_update(&mut ema.w1, &predictor.w1, JEPA_EMA_DECAY);
                crate::jepa::ema_update(&mut ema.b1, &predictor.b1, JEPA_EMA_DECAY);
                crate::jepa::ema_update(&mut ema.w2, &predictor.w2, JEPA_EMA_DECAY);
                crate::jepa::ema_update(&mut ema.b2, &predictor.b2, JEPA_EMA_DECAY);
            }
            input_gradients
        }
        (RecurrentLayerCache::Titans(cache), RunnableMixerKind::Titans) => {
            let (input_gradients, parameter_gradients) = titans
                .as_ref()
                .expect("Titans cache requires memory parameters")
                .backward(cache, output_gradients);
            let memory = titans.as_mut().expect("Titans parameters remain present");
            let mut parameters = memory.params_flat();
            for (parameter, gradient) in parameters.iter_mut().zip(parameter_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            memory
                .set_params_flat(&parameters)
                .expect("Titans BPTT update keeps parameters finite");
            input_gradients
        }
        (RecurrentLayerCache::Rma(cache), RunnableMixerKind::Rma) => {
            let (input_gradients, parameter_gradients) = rma
                .as_ref()
                .expect("RMA cache requires slot-memory parameters")
                .backward(cache, output_gradients);
            let memory = rma.as_mut().expect("RMA parameters remain present");
            let mut parameters = memory.params_flat();
            for (parameter, gradient) in parameters.iter_mut().zip(parameter_gradients) {
                *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
            }
            memory
                .set_params_flat(&parameters)
                .expect("RMA BPTT update keeps parameters finite");
            input_gradients
        }
        (RecurrentLayerCache::Rosa { input_start, cache }, RunnableMixerKind::Rosa) => {
            let gradients = rosa
                .as_ref()
                .expect("ROSA sequence cache requires recurrence parameters")
                .backward(
                    cache,
                    &output_gradients[*input_start..*input_start + cache.inputs.len()],
                );
            rosa.as_mut()
                .expect("ROSA recurrence parameters remain present")
                .apply_gradients(&gradients, learning_rate);
            let mut input_gradients = output_gradients.to_vec();
            input_gradients[*input_start..*input_start + cache.inputs.len()]
                .clone_from_slice(&gradients.input);
            input_gradients
        }
        _ => unreachable!("validated model caches match their recurrence layers"),
    }
}

fn evaluate_recurrent(model: &SeededContextModel, examples: &[RecurrentExample]) -> (f32, f32) {
    // Parameters remain fixed through an evaluation pass, so compact projection matrices can be
    // generated once and reused across examples. TTT stays request-local in the helper below.
    let projection_cache = if examples.is_empty() {
        None
    } else {
        RecurrentTanhRnnInferenceCache::from_model(model)
    };
    let mut loss = 0.0;
    let mut correct = 0;
    for example in examples {
        let probabilities = recurrent_inference_probabilities_with_projection_cache(
            model,
            &example.context_ids,
            projection_cache.as_ref(),
        );
        loss -= probabilities[example.target].max(1e-12).ln();
        let predicted = probabilities
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map_or(0, |(index, _)| index);
        correct += usize::from(predicted == example.target);
    }
    (
        loss / examples.len() as f32,
        correct as f32 * 100.0 / examples.len() as f32,
    )
}

fn train_one(model: &mut SeededContextModel, example: (usize, usize), learning_rate: f32) {
    let (context, target) = example;
    let probabilities = probabilities(model, context);
    let mut errors = probabilities;
    errors[target] -= 1.0;

    for (output, error) in errors.iter().copied().enumerate() {
        model.bias[output] -= learning_rate * error;
    }
    for basis in 0..model.rank {
        let gradient = errors
            .iter()
            .enumerate()
            .map(|(output, error)| {
                error * generated_trit(model.seed, context, output, basis) as f32
            })
            .sum::<f32>();
        let index = context * model.rank + basis;
        model.coefficients[index] -= learning_rate * gradient;
    }
}

fn evaluate(model: &SeededContextModel, examples: &[(usize, usize)]) -> (f32, f32) {
    let mut loss = 0.0;
    let mut correct = 0;
    for (context, target) in examples.iter().copied() {
        let probabilities = probabilities(model, context);
        loss -= probabilities[target].max(1e-12).ln();
        let predicted = probabilities
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map_or(0, |(index, _)| index);
        correct += usize::from(predicted == target);
    }
    (
        loss / examples.len() as f32,
        correct as f32 * 100.0 / examples.len() as f32,
    )
}

pub fn predict_next_character(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_some() {
        return Err("This checkpoint predicts BPE tokens; use predict_next_token instead.".into());
    }
    predict_next_symbols(model, context, limit)
}

/// Rank next-token candidates from an integrated BPE model without converting token labels into
/// individual characters.
pub fn predict_next_token(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_none() {
        return Err(
            "This checkpoint is character-level; use predict_next_character instead.".into(),
        );
    }
    predict_next_symbols(model, context, limit)
}

/// Rank next-token candidates while regenerating compact tanh-RNN projections per multiply.
/// This avoids the transient dense projection cache at additional PRNG/factorization cost and is
/// limited to adapter-free all-tanh-RNN BPE checkpoints without TTT. The standard
/// `predict_next_token` API remains unchanged.
pub fn predict_next_token_with_on_demand_tanh_rnn_projections(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_none() {
        return Err(
            "This checkpoint is character-level; use predict_next_character instead.".into(),
        );
    }
    validate_model(model)?;
    validate_on_demand_tanh_rnn_projection_support(model)?;
    let context_ids = context_ids_from_text(model, context);
    let probabilities =
        recurrent_base_probabilities_with_on_demand_projection_reconstruction(model, &context_ids)
            .map(|(probabilities, _)| probabilities)
            .ok_or_else(|| {
                "On-demand tanh-RNN projection reconstruction became ineligible during prediction."
                    .to_string()
            })?;
    Ok(rank_next_symbols(model, probabilities, limit))
}

/// Rank BPE candidates using a caller's projection-cache payload budget. This caches all seeded
/// layers when they fit; otherwise an exhaustive whole-layer subset search maximizes estimated
/// reconstruction work avoided within budget, and remaining layers are regenerated per multiply.
/// The result reports cached layer indices and total/avoided heuristic reconstruction-work units per
/// recurrent step; these are not FLOPs or measured latency and exclude one-time cache construction.
/// The payload budget is not a peak-memory limit.
pub fn predict_next_token_with_tanh_rnn_projection_cache_budget(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    projection_cache_budget_bytes: usize,
) -> Result<TanhRnnProjectionBudgetedPrediction, String> {
    validate_budgeted_bpe_prediction_model(model)?;
    let plan = plan_tanh_rnn_projection_cache_budget(model, projection_cache_budget_bytes);
    predict_budgeted_next_token_with_plan(
        model,
        context,
        limit,
        projection_cache_budget_bytes,
        &plan,
    )
}

/// Rank candidates for several BPE prompts while sharing one cache-budget plan and its selected
/// projection cache across the batch. This avoids rebuilding selected projection matrices for each
/// prompt; TTT and non-eligible models are rejected. The batch is capped at 64 contexts, each result
/// repeats the same selection metadata, and the payload budget is not a peak-memory limit.
pub fn predict_next_tokens_with_tanh_rnn_projection_cache_budget(
    model: &SeededContextModel,
    contexts: &[&str],
    limit: usize,
    projection_cache_budget_bytes: usize,
) -> Result<Vec<TanhRnnProjectionBudgetedPrediction>, String> {
    validate_budgeted_bpe_prediction_model(model)?;
    if contexts.len() > MAX_TANH_RNN_BUDGETED_PREDICTION_BATCH {
        return Err(format!(
            "Projection-budget prediction batches are limited to {MAX_TANH_RNN_BUDGETED_PREDICTION_BATCH} contexts."
        ));
    }
    if contexts.is_empty() {
        return Ok(Vec::new());
    }
    let plan = plan_tanh_rnn_projection_cache_budget(model, projection_cache_budget_bytes);
    contexts
        .iter()
        .map(|context| {
            predict_budgeted_next_token_with_plan(
                model,
                context,
                limit,
                projection_cache_budget_bytes,
                &plan,
            )
        })
        .collect()
}

fn validate_budgeted_bpe_prediction_model(model: &SeededContextModel) -> Result<(), String> {
    if model.tokenizer.is_none() {
        return Err(
            "This checkpoint is character-level; use predict_next_character instead.".into(),
        );
    }
    validate_model(model)?;
    validate_on_demand_tanh_rnn_projection_support(model)
}

fn predict_budgeted_next_token_with_plan(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    projection_cache_budget_bytes: usize,
    plan: &TanhRnnProjectionCacheBudgetPlan,
) -> Result<TanhRnnProjectionBudgetedPrediction, String> {
    let context_ids = context_ids_from_text(model, context);
    let probabilities = match plan.estimate.strategy {
        TanhRnnProjectionGenerationStrategy::Cached => {
            recurrent_base_probabilities_with_projection_cache(
                model,
                &context_ids,
                plan.projection_cache.as_ref(),
            )
        }
        TanhRnnProjectionGenerationStrategy::PartiallyCached
        | TanhRnnProjectionGenerationStrategy::OnDemand => {
            recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
                model,
                &context_ids,
                plan.projection_cache.as_ref(),
            )
            .map(|(probabilities, _)| probabilities)
            .ok_or_else(|| {
                "The selected tanh-RNN projection reconstruction strategy became ineligible during prediction."
                    .to_string()
            })?
        }
    };
    Ok(TanhRnnProjectionBudgetedPrediction {
        predictions: rank_next_symbols(model, probabilities, limit),
        strategy: plan.estimate.strategy,
        estimated_cached_projection_f32_bytes: plan
            .estimate
            .estimated_full_projection_cache_f32_bytes,
        selected_projection_cache_f32_bytes: plan.estimate.selected_projection_cache_f32_bytes,
        cached_projection_layers: plan.estimate.cached_projection_layers,
        cached_projection_layer_indices: plan.estimate.cached_projection_layer_indices.clone(),
        estimated_projection_reconstruction_work_units_per_step: plan
            .estimate
            .estimated_projection_reconstruction_work_units_per_step,
        estimated_projection_reconstruction_work_units_avoided_per_step: plan
            .estimate
            .estimated_projection_reconstruction_work_units_avoided_per_step,
        projection_cache_budget_bytes,
    })
}

fn predict_next_symbols(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
) -> Result<Vec<(String, f32)>, String> {
    validate_model(model)?;
    let context_ids = context_ids_from_text(model, context);
    let context_id = context_bucket(
        &context_ids,
        model.context_length,
        model.context_buckets,
        model.vocabulary.len(),
    );
    let probabilities = if model.recurrent.is_some() {
        recurrent_probabilities(model, &context_ids)
    } else {
        probabilities(model, context_id)
    };
    Ok(rank_next_symbols(model, probabilities, limit))
}

/// Opt-in compute-for-memory prediction path for non-recurrent models.
/// Uses row-block readout reconstruction instead of per-weight on-the-fly generation.
pub fn predict_next_symbols_with_readout_row_block(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    row_block: usize,
) -> Result<Vec<(String, f32)>, String> {
    validate_model(model)?;
    if model.recurrent.is_some() {
        return Err(
            "Row-block readout prediction currently supports non-recurrent models only.".into(),
        );
    }
    let context_ids = context_ids_from_text(model, context);
    let context_id = context_bucket(
        &context_ids,
        model.context_length,
        model.context_buckets,
        model.vocabulary.len(),
    );
    let probabilities = probabilities_with_readout_row_block(model, context_id, row_block)?;
    Ok(rank_next_symbols(model, probabilities, limit))
}

/// Opt-in row-block readout prediction for non-recurrent character models.
pub fn predict_next_character_with_readout_row_block(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    row_block: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_some() {
        return Err(
            "This checkpoint predicts BPE tokens; use predict_next_token_with_readout_row_block instead."
                .into(),
        );
    }
    predict_next_symbols_with_readout_row_block(model, context, limit, row_block)
}

/// Opt-in row-block readout prediction for non-recurrent BPE token models.
pub fn predict_next_token_with_readout_row_block(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    row_block: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_none() {
        return Err(
            "This checkpoint is character-level; use predict_next_character_with_readout_row_block instead."
                .into(),
        );
    }
    predict_next_symbols_with_readout_row_block(model, context, limit, row_block)
}

/// Opt-in recurrent prediction using row-block materialization for the hidden->basis projection.
/// This is a compute-for-memory diagnostic path; standard prediction is unchanged.
pub fn predict_next_symbols_with_projection_row_block(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    projection_row_block: usize,
) -> Result<Vec<(String, f32)>, String> {
    validate_model(model)?;
    if model.recurrent.is_none() {
        return Err(
            "Projection row-block prediction currently supports recurrent models only.".into(),
        );
    }
    let context_ids = context_ids_from_text(model, context);
    let probabilities = recurrent_probabilities_with_projection_row_block_for_context(
        model,
        &context_ids,
        projection_row_block,
    )?;
    Ok(rank_next_symbols(model, probabilities, limit))
}

/// Opt-in recurrent prediction wrapper for character-level checkpoints.
pub fn predict_next_character_with_projection_row_block(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    projection_row_block: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_some() {
        return Err("This checkpoint predicts BPE tokens; use predict_next_token_with_projection_row_block instead.".into());
    }
    predict_next_symbols_with_projection_row_block(model, context, limit, projection_row_block)
}

/// Opt-in recurrent prediction wrapper for BPE token checkpoints.
pub fn predict_next_token_with_projection_row_block(
    model: &SeededContextModel,
    context: &str,
    limit: usize,
    projection_row_block: usize,
) -> Result<Vec<(String, f32)>, String> {
    if model.tokenizer.is_none() {
        return Err("This checkpoint is character-level; use predict_next_character_with_projection_row_block instead.".into());
    }
    predict_next_symbols_with_projection_row_block(model, context, limit, projection_row_block)
}

fn rank_next_symbols(
    model: &SeededContextModel,
    probabilities: Vec<f32>,
    limit: usize,
) -> Vec<(String, f32)> {
    let mut predictions = model
        .vocabulary
        .iter()
        .cloned()
        .zip(probabilities)
        .collect::<Vec<_>>();
    predictions.sort_by(|left, right| right.1.total_cmp(&left.1));
    predictions.truncate(limit.min(predictions.len()));
    predictions
}

/// Generate a bounded text continuation from the trained procedural model. Character checkpoints
/// emit characters; token checkpoints decode BPE token IDs. Prompt and output condition each step
/// through the configured bounded context; an empty recurrent prompt starts from the zero state.
/// This is not instruction-following inference.
pub fn generate_text(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    generate_text_internal(
        model,
        prompt,
        prompt,
        max_characters,
        temperature,
        sampling_seed,
        None,
        true,
    )
}

/// Opt-in compute-for-memory generation path for non-recurrent models.
/// Uses row-block readout reconstruction per step instead of per-weight on-the-fly generation.
pub fn generate_text_with_readout_row_block(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    row_block: usize,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    if model.recurrent.is_some() {
        return Err(
            "Row-block readout generation currently supports non-recurrent models only.".into(),
        );
    }
    let mut context_ids = context_ids_from_text(model, prompt);
    let prompt_hash = prompt
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    let mut random = SplitMix64(model.seed ^ sampling_seed ^ prompt_hash);
    let mut output = String::with_capacity(max_characters);

    for _ in 0..max_characters {
        let context_id = context_bucket(
            &context_ids,
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        );
        let probabilities_for_step =
            probabilities_with_readout_row_block(model, context_id, row_block)?;
        let mut probabilities = probabilities_for_step
            .into_iter()
            .map(|probability| probability.powf(1.0 / temperature))
            .collect::<Vec<_>>();
        let total = probabilities.iter().sum::<f32>();
        if !total.is_finite() || total <= 0.0 {
            return Err("Procedural model produced an invalid sampling distribution.".to_string());
        }
        for probability in &mut probabilities {
            *probability /= total;
        }

        let draw = (random.next() as f64 / (u64::MAX as f64 + 1.0)) as f32;
        let mut cumulative = 0.0;
        let mut selected = probabilities.len().saturating_sub(1);
        for (index, probability) in probabilities.iter().copied().enumerate() {
            cumulative += probability;
            if draw < cumulative {
                selected = index;
                break;
            }
        }

        if let Some(tokenizer) = &model.tokenizer {
            let generated_text = tokenizer.decode(&[selected]);
            let remaining_characters = max_characters.saturating_sub(output.chars().count());
            output.extend(generated_text.chars().take(remaining_characters));
            context_ids.push(selected);
        } else {
            let token = &model.vocabulary[selected];
            let generated_character = token.chars().next().filter(|_| token != "<unk>");
            output.push(generated_character.unwrap_or('?'));
            let context_token = if generated_character.is_some() {
                selected
            } else {
                0
            };
            context_ids.push(context_token);
        }
        if context_ids.len() > model.context_length {
            context_ids.remove(0);
        }
        if output.chars().count() >= max_characters {
            break;
        }
    }

    Ok(output)
}

/// Opt-in recurrent text generation using row-block materialization for the hidden->basis
/// projection on each token step. This bounds projection reconstruction to `row_block * rank`
/// f32 values per step; default generation and its projection cache strategy are unchanged.
pub fn generate_text_with_projection_row_block(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    projection_row_block: usize,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    if model.recurrent.is_none() {
        return Err(
            "Projection row-block generation currently supports recurrent models only.".into(),
        );
    }
    let mut context_ids = context_ids_from_text(model, prompt);
    let prompt_hash = prompt
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    let mut random = SplitMix64(model.seed ^ sampling_seed ^ prompt_hash);
    let mut output = String::with_capacity(max_characters);

    for _ in 0..max_characters {
        let probabilities_for_step = recurrent_probabilities_with_projection_row_block_for_context(
            model,
            &context_ids,
            projection_row_block,
        )?;
        let mut probabilities = probabilities_for_step
            .into_iter()
            .map(|probability| probability.powf(1.0 / temperature))
            .collect::<Vec<_>>();
        let total = probabilities.iter().sum::<f32>();
        if !total.is_finite() || total <= 0.0 {
            return Err("Procedural model produced an invalid sampling distribution.".to_string());
        }
        for probability in &mut probabilities {
            *probability /= total;
        }
        let draw = (random.next() as f64 / (u64::MAX as f64 + 1.0)) as f32;
        let mut cumulative = 0.0;
        let mut selected = probabilities.len().saturating_sub(1);
        for (index, probability) in probabilities.iter().copied().enumerate() {
            cumulative += probability;
            if draw < cumulative {
                selected = index;
                break;
            }
        }

        if let Some(tokenizer) = &model.tokenizer {
            let generated_text = tokenizer.decode(&[selected]);
            let remaining_characters = max_characters.saturating_sub(output.chars().count());
            output.extend(generated_text.chars().take(remaining_characters));
            context_ids.push(selected);
        } else {
            let token = &model.vocabulary[selected];
            let generated_character = token.chars().next().filter(|_| token != "<unk>");
            output.push(generated_character.unwrap_or('?'));
            context_ids.push(if generated_character.is_some() {
                selected
            } else {
                0
            });
        }
        if context_ids.len() > model.context_length {
            context_ids.remove(0);
        }
        if output.chars().count() >= max_characters {
            break;
        }
    }
    Ok(output)
}

/// Explicit transient-memory plan for reconstructing the recurrent hidden->basis projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionRowBlockPlan {
    pub hidden_dim: usize,
    pub rank: usize,
    pub requested_budget_bytes: usize,
    pub row_block: usize,
    pub row_block_count: usize,
    pub transient_projection_bytes: usize,
    pub dense_projection_f32_bytes: usize,
    /// False only when the requested budget is smaller than one complete projection row.
    pub budget_satisfied: bool,
}

/// Plan a recurrent projection row block under a transient f32 payload budget.
/// A single row is the minimum possible allocation, so a sub-row budget is reported as unsatisfied.
pub fn plan_projection_row_block_for_budget(
    model: &SeededContextModel,
    budget_bytes: usize,
) -> Result<ProjectionRowBlockPlan, String> {
    validate_model(model)?;
    let hidden_dim = model
        .recurrent
        .as_ref()
        .map(|mixer| mixer.hidden_dim)
        .filter(|dimension| *dimension > 0)
        .ok_or_else(|| {
            "Projection row-block planning requires a recurrent model with hidden_dim > 0."
                .to_string()
        })?;
    let rank = model.rank.max(1);
    let row_block = crate::procedural::plan_row_block_for_budget(hidden_dim, rank, budget_bytes);
    let transient_projection_bytes = row_block
        .saturating_mul(rank)
        .saturating_mul(std::mem::size_of::<f32>());
    let dense_projection_f32_bytes = hidden_dim
        .saturating_mul(rank)
        .saturating_mul(std::mem::size_of::<f32>());
    Ok(ProjectionRowBlockPlan {
        hidden_dim,
        rank,
        requested_budget_bytes: budget_bytes,
        row_block,
        row_block_count: hidden_dim.div_ceil(row_block),
        transient_projection_bytes,
        dense_projection_f32_bytes,
        budget_satisfied: transient_projection_bytes <= budget_bytes,
    })
}

/// Text plus the projection-buffer plan selected from an explicit memory budget.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionBudgetedGeneration {
    pub text: String,
    pub plan: ProjectionRowBlockPlan,
}

/// Recurrent generation with a projection-row-block size selected from a byte budget.
/// The budget applies only to the materialized projection row block, not total process memory.
pub fn generate_text_with_projection_memory_budget(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    projection_budget_bytes: usize,
) -> Result<ProjectionBudgetedGeneration, String> {
    let plan = plan_projection_row_block_for_budget(model, projection_budget_bytes)?;
    let text = generate_text_with_projection_row_block(
        model,
        prompt,
        max_characters,
        temperature,
        sampling_seed,
        plan.row_block,
    )?;
    Ok(ProjectionBudgetedGeneration { text, plan })
}

#[derive(Debug, Clone)]
pub struct RecurrentProjectionRowBlockGenerationBenchmark {
    pub row_block: usize,
    pub hidden_dim: usize,
    pub rank: usize,
    pub row_block_payload_bytes: usize,
    pub dense_projection_f32_payload_bytes: usize,
    pub max_characters: usize,
    pub output_matches: bool,
    pub on_the_fly_elapsed: std::time::Duration,
    pub row_block_elapsed: std::time::Duration,
}

/// Compare standard recurrent generation with the opt-in projection-row-block path.
pub fn benchmark_recurrent_projection_row_block_generation(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    projection_row_block: usize,
) -> Result<RecurrentProjectionRowBlockGenerationBenchmark, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    let hidden_dim = model
        .recurrent
        .as_ref()
        .map(|mixer| mixer.hidden_dim)
        .ok_or_else(|| "Projection row-block generation requires a recurrent model.".to_string())?;
    let row_block = projection_row_block.max(1).min(hidden_dim);

    let start = std::time::Instant::now();
    let standard = generate_text(model, prompt, max_characters, temperature, sampling_seed)?;
    let on_the_fly_elapsed = start.elapsed();
    let start = std::time::Instant::now();
    let blocked = generate_text_with_projection_row_block(
        model,
        prompt,
        max_characters,
        temperature,
        sampling_seed,
        row_block,
    )?;
    let row_block_elapsed = start.elapsed();

    Ok(RecurrentProjectionRowBlockGenerationBenchmark {
        row_block,
        hidden_dim,
        rank: model.rank,
        row_block_payload_bytes: row_block
            .saturating_mul(model.rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        dense_projection_f32_payload_bytes: hidden_dim
            .saturating_mul(model.rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        max_characters,
        output_matches: standard == blocked,
        on_the_fly_elapsed,
        row_block_elapsed,
    })
}

const MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS: usize = 512;

/// Generate text from a compact tanh-RNN checkpoint without retaining dense projection matrices.
/// Seeded projection scalars are regenerated at each multiply; when the bounded context slides, the
/// recurrent state is rebuilt directly from the current window. This trades compute for lower
/// transient projection-cache payload and is limited to 512 output characters, adapter-free
/// all-tanh-RNN stacks, and no TTT. It returns an error for dense-only or otherwise ineligible
/// checkpoints. Standard [`generate_text`] continues to use the request-local projection cache.
pub fn generate_text_with_on_demand_tanh_rnn_projections(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    if max_characters > MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS {
        return Err(format!(
            "On-demand tanh-RNN projection generation is capped at {MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS} output characters."
        ));
    }
    validate_on_demand_tanh_rnn_projection_support(model)?;
    generate_text_internal_with_projection_cache(
        model,
        prompt,
        prompt,
        max_characters,
        temperature,
        sampling_seed,
        None,
        true,
        false,
    )
}

/// Generate from a compact eligible tanh-RNN checkpoint under a projection-cache payload budget.
/// Full caching is used when it fits; otherwise an exhaustive whole-layer subset search chooses the
/// cache that maximizes estimated reconstruction work avoided within the budget. Uncached compact
/// layers are regenerated per multiply. Results report cached indices and total/avoided heuristic
/// work units per recurrent step (not FLOPs or measured latency; excludes one-time cache build).
/// The budget is not a peak-memory cap, and generation with any on-demand layers is capped at 512.
pub fn generate_text_with_tanh_rnn_projection_cache_budget(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    projection_cache_budget_bytes: usize,
) -> Result<TanhRnnProjectionBudgetedGeneration, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    validate_on_demand_tanh_rnn_projection_support(model)?;

    let estimated_full_projection_cache_f32_bytes = model
        .seed_weight_storage_profile()
        .tanh_rnn_projection_dense_f32_equivalent_bytes;
    if max_characters > MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS
        && projection_cache_budget_bytes < estimated_full_projection_cache_f32_bytes
    {
        return Err(format!(
            "The projection-cache budget requires per-multiply reconstruction, which is capped at {MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS} output characters; increase the budget or reduce the requested output."
        ));
    }
    let plan = plan_tanh_rnn_projection_cache_budget(model, projection_cache_budget_bytes);
    let text = generate_text_internal_with_projection_cache_ref(
        model,
        prompt,
        prompt,
        max_characters,
        temperature,
        sampling_seed,
        None,
        true,
        plan.projection_cache.as_ref(),
        plan.estimate.strategy != TanhRnnProjectionGenerationStrategy::Cached,
    )?;
    Ok(TanhRnnProjectionBudgetedGeneration {
        text,
        strategy: plan.estimate.strategy,
        estimated_cached_projection_f32_bytes: plan
            .estimate
            .estimated_full_projection_cache_f32_bytes,
        selected_projection_cache_f32_bytes: plan.estimate.selected_projection_cache_f32_bytes,
        cached_projection_layers: plan.estimate.cached_projection_layers,
        cached_projection_layer_indices: plan.estimate.cached_projection_layer_indices,
        estimated_projection_reconstruction_work_units_per_step: plan
            .estimate
            .estimated_projection_reconstruction_work_units_per_step,
        estimated_projection_reconstruction_work_units_avoided_per_step: plan
            .estimate
            .estimated_projection_reconstruction_work_units_avoided_per_step,
        projection_cache_budget_bytes,
    })
}

/// Generate with a local image projected into the same recurrent input space as text.
/// The image projection is fixed and seed-derived; it is not visually trained or a vision model.
pub fn generate_text_with_image(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    image_path: &Path,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    let mixer = model.recurrent.as_ref().ok_or_else(|| {
        "Image conditioning requires the trained recurrent model; no fallback is used.".to_string()
    })?;
    let image_input = project_local_image(image_path, model.seed, mixer.embedding_dim)?;
    generate_text_with_multimodal_input(
        model,
        prompt,
        text_input,
        &image_input,
        max_characters,
        temperature,
        sampling_seed,
    )
}

/// Decode bounded local audio to 16 kHz mono chunks, project them from the procedural seed, and
/// condition the existing recurrent model. This is untrained conditioning, not speech recognition.
pub fn generate_text_with_audio(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    audio_path: &Path,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    let mixer = model.recurrent.as_ref().ok_or_else(|| {
        "Audio conditioning requires the trained recurrent model; no fallback is used.".to_string()
    })?;
    let samples = decode_local_audio_pcm(audio_path)?;
    let audio_input = project_audio_pcm(
        &samples,
        AUDIO_SAMPLE_RATE_HZ,
        model.seed,
        mixer.embedding_dim,
    )?;
    generate_text_with_multimodal_input(
        model,
        prompt,
        text_input,
        &audio_input,
        max_characters,
        temperature,
        sampling_seed,
    )
}

/// Decode bounded local video frames and its optional embedded audio, project both with the
/// procedural seed, then condition the same recurrent model. No semantic media encoder is used.
pub fn generate_text_with_video(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    video_path: &Path,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    let mixer = model.recurrent.as_ref().ok_or_else(|| {
        "Video conditioning requires the trained recurrent model; no fallback is used.".to_string()
    })?;
    let decoded = decode_local_video(video_path)?;
    let frames = decoded
        .frames
        .iter()
        .map(|frame| SampledVideoFrame {
            timestamp_seconds: frame.timestamp_seconds,
            rgb: &frame.rgb,
        })
        .collect::<Vec<_>>();
    let video_input = project_sampled_video(
        &frames,
        decoded.audio_samples.as_deref(),
        AUDIO_SAMPLE_RATE_HZ,
        model.seed,
        mixer.embedding_dim,
    )?;
    generate_text_with_multimodal_input(
        model,
        prompt,
        text_input,
        &video_input,
        max_characters,
        temperature,
        sampling_seed,
    )
}

/// Generate from one ordered bundle of local image, audio, and/or video files. Per-file token
/// timestamps remain local metadata, while file order and each video's internal frame/audio order
/// are preserved in the shared recurrent stream. The frontends are procedural projections, not
/// semantic media encoders.
pub fn generate_text_with_media_parts(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    media_paths: &[PathBuf],
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    let mixer = model.recurrent.as_ref().ok_or_else(|| {
        "Media conditioning requires the trained recurrent model; no fallback is used.".to_string()
    })?;
    let media_input = project_local_media_parts(media_paths, model.seed, mixer.embedding_dim)?;
    generate_text_with_multimodal_input(
        model,
        prompt,
        text_input,
        &media_input,
        max_characters,
        temperature,
        sampling_seed,
    )
}

/// Generate with a preprojected multimodal stream. Image, audio, and sampled-video
/// vectors are consumed by the same recurrent mixer and readout as character embeddings.
/// The projectors are seed-generated and untrained; this does not imply media understanding.
pub(crate) fn generate_text_with_multimodal_input(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    input: &ProjectedMultimodalInput,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
) -> Result<String, String> {
    validate_model(model)?;
    validate_generation_arguments(max_characters, temperature)?;
    let mixer = model.recurrent.as_ref().ok_or_else(|| {
        "Multimodal conditioning requires the trained recurrent model; no fallback is used."
            .to_string()
    })?;
    if input.embedding_dim != mixer.embedding_dim
        || input.tokens.is_empty()
        || input.tokens.len() > MAX_MULTIMODAL_TOKENS
        || input.tokens.iter().any(|token| {
            token.embedding.len() != mixer.embedding_dim
                || token.embedding.iter().any(|value| !value.is_finite())
                || !token.timestamp_seconds.is_finite()
        })
    {
        return Err(
            "Multimodal input shape, token count, or values do not match the recurrent model."
                .into(),
        );
    }
    generate_text_internal(
        model,
        prompt,
        text_input,
        max_characters,
        temperature,
        sampling_seed,
        Some(input),
        true,
    )
}

fn validate_generation_arguments(max_characters: usize, temperature: f32) -> Result<(), String> {
    if !(1..=4096).contains(&max_characters) {
        return Err(
            "Procedural generation must request between 1 and 4096 characters.".to_string(),
        );
    }
    if !temperature.is_finite() || !(0.2..=2.0).contains(&temperature) {
        return Err("Generation temperature must be finite and between 0.2 and 2.0.".to_string());
    }
    Ok(())
}

fn generate_text_internal(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    allow_incremental_tanh_state: bool,
) -> Result<String, String> {
    generate_text_internal_with_projection_cache(
        model,
        prompt,
        text_input,
        max_characters,
        temperature,
        sampling_seed,
        multimodal_input,
        allow_incremental_tanh_state,
        true,
    )
}

#[allow(clippy::too_many_arguments)] // Keep the internal generation inputs explicit at call sites.
fn generate_text_internal_with_projection_cache(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    allow_incremental_tanh_state: bool,
    reuse_projection_cache: bool,
) -> Result<String, String> {
    let projection_cache = if model.ttt_e2e || !reuse_projection_cache {
        None
    } else {
        RecurrentTanhRnnInferenceCache::from_model(model)
    };
    generate_text_internal_with_projection_cache_ref(
        model,
        prompt,
        text_input,
        max_characters,
        temperature,
        sampling_seed,
        multimodal_input,
        allow_incremental_tanh_state,
        projection_cache.as_ref(),
        !reuse_projection_cache && !model.ttt_e2e,
    )
}

#[allow(clippy::too_many_arguments)] // The prepared cache and reconstruction policy are explicit.
fn generate_text_internal_with_projection_cache_ref(
    model: &SeededContextModel,
    prompt: &str,
    text_input: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    allow_incremental_tanh_state: bool,
    projection_cache: Option<&RecurrentTanhRnnInferenceCache>,
    reconstruct_missing_projection_layers_on_demand: bool,
) -> Result<String, String> {
    let mut context_ids = context_ids_from_text(model, text_input);
    let prompt_hash = prompt
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    let mut random = SplitMix64(model.seed ^ sampling_seed ^ prompt_hash);
    let mut output = String::with_capacity(max_characters);
    let mut incremental_generation_active = allow_incremental_tanh_state
        && multimodal_input.is_none()
        && context_ids.len() < model.context_length
        && supports_incremental_tanh_rnn_generation(model);
    let mut incremental_state = if incremental_generation_active {
        TanhRnnGenerationState::from_context(model, &context_ids, projection_cache)
    } else {
        None
    };

    for _ in 0..max_characters {
        let context_id = context_bucket(
            &context_ids,
            model.context_length,
            model.context_buckets,
            model.vocabulary.len(),
        );
        let probabilities_for_step = if incremental_generation_active {
            incremental_state
                .as_ref()
                .expect("enabled incremental tanh-RNN state is initialized")
                .probabilities(model, context_id)
        } else {
            match multimodal_input {
                Some(media) => recurrent_probabilities_with_multimodal_and_projection_cache(
                    model,
                    &context_ids,
                    media,
                    projection_cache,
                ),
                None if model.recurrent.is_some()
                    && reconstruct_missing_projection_layers_on_demand =>
                {
                    recurrent_base_probabilities_with_projection_cache_and_on_demand_reconstruction(
                        model,
                        &context_ids,
                        projection_cache,
                    )
                    .map(|(probabilities, _)| probabilities)
                    .ok_or_else(|| {
                        "On-demand projection reconstruction became ineligible during generation."
                            .to_string()
                    })?
                }
                None if model.recurrent.is_some() => {
                    recurrent_inference_probabilities_with_projection_cache(
                        model,
                        &context_ids,
                        projection_cache,
                    )
                }
                None => probabilities(model, context_id),
            }
        };
        let mut probabilities = probabilities_for_step
            .into_iter()
            .map(|probability| probability.powf(1.0 / temperature))
            .collect::<Vec<_>>();
        let total = probabilities.iter().sum::<f32>();
        if !total.is_finite() || total <= 0.0 {
            return Err("Procedural model produced an invalid sampling distribution.".to_string());
        }
        for probability in &mut probabilities {
            *probability /= total;
        }

        let draw = (random.next() as f64 / (u64::MAX as f64 + 1.0)) as f32;
        let mut cumulative = 0.0;
        let mut selected = probabilities.len().saturating_sub(1);
        for (index, probability) in probabilities.iter().copied().enumerate() {
            cumulative += probability;
            if draw < cumulative {
                selected = index;
                break;
            }
        }
        let context_was_full = context_ids.len() >= model.context_length;
        let appended_context_id = if let Some(tokenizer) = &model.tokenizer {
            let generated_text = tokenizer.decode(&[selected]);
            let remaining_characters = max_characters.saturating_sub(output.chars().count());
            output.extend(generated_text.chars().take(remaining_characters));
            context_ids.push(selected);
            selected
        } else {
            let token = &model.vocabulary[selected];
            let generated_character = token.chars().next().filter(|_| token != "<unk>");
            output.push(generated_character.unwrap_or('?'));
            let context_token = if generated_character.is_some() {
                selected
            } else {
                0
            };
            context_ids.push(context_token);
            context_token
        };
        if context_ids.len() > model.context_length {
            context_ids.remove(0);
        }
        if incremental_generation_active {
            if context_was_full {
                // Sliding the bounded window drops history that cannot be removed from an RNN state.
                incremental_generation_active = false;
                incremental_state = None;
            } else if let Some(state) = incremental_state.as_mut() {
                state.advance(model, appended_context_id, projection_cache);
            }
        }
        if output.chars().count() >= max_characters {
            break;
        }
    }

    Ok(output)
}

fn context_ids_from_text(model: &SeededContextModel, text: &str) -> Vec<usize> {
    if let Some(tokenizer) = &model.tokenizer {
        return tokenizer.encode_suffix(text, model.context_length);
    }
    let suffix = text
        .chars()
        .rev()
        .take(model.context_length)
        .collect::<String>();
    let normalized = suffix.chars().rev().collect::<String>().to_lowercase();
    normalized
        .chars()
        .take(model.context_length)
        .map(|character| {
            model
                .vocabulary
                .iter()
                .position(|token| token == &character.to_string())
                .unwrap_or(0)
        })
        .collect()
}

fn context_bucket(
    context_ids: &[usize],
    context_length: usize,
    bucket_count: usize,
    vocabulary_size: usize,
) -> usize {
    if context_ids.is_empty() {
        return 0;
    }
    // Version-1 checkpoints had one coefficient row per vocabulary symbol.
    if context_length == 1 && bucket_count == vocabulary_size {
        return context_ids
            .last()
            .copied()
            .unwrap_or(0)
            .min(bucket_count - 1);
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (position, token_id) in context_ids.iter().copied().enumerate() {
        hash ^= (token_id as u64).wrapping_add((position as u64).wrapping_mul(0x9e37_79b9));
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        hash = mix64(hash);
    }
    (hash % bucket_count as u64) as usize
}

fn probabilities(model: &SeededContextModel, context: usize) -> Vec<f32> {
    let mut logits = model.bias.clone();
    for (output, logit) in logits.iter_mut().enumerate() {
        for basis in 0..model.rank {
            *logit += model.coefficients[context * model.rank + basis]
                * generated_trit(model.seed, context, output, basis) as f32;
        }
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for logit in &mut logits {
        *logit = (*logit - maximum).exp();
        total += *logit;
    }
    for probability in &mut logits {
        *probability /= total;
    }
    logits
}

#[derive(Debug, Clone)]
pub struct ReadoutRowBlockEvaluationReport {
    pub context_buckets: usize,
    pub vocabulary_size: usize,
    pub rank: usize,
    pub row_block: usize,
    pub contexts_evaluated: usize,
    pub max_probability_difference: f32,
    pub on_the_fly_elapsed: std::time::Duration,
    pub row_block_elapsed: std::time::Duration,
    pub row_block_payload_bytes: usize,
    pub dense_basis_f32_payload_bytes: usize,
    pub seed_payload_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct ReadoutRowBlockGenerationBenchmark {
    pub row_block: usize,
    pub max_characters: usize,
    pub default_elapsed: std::time::Duration,
    pub row_block_elapsed: std::time::Duration,
    pub output_matches: bool,
    pub row_block_payload_bytes: usize,
    pub dense_basis_f32_payload_bytes: usize,
}

/// Diagnostic: seed-search a procedural 2D scheme against the model's actual readout basis tensor.
/// This is a compute-for-memory / "store seed not weights" approximation probe, not training.
pub fn approximate_model_readout_basis_with_seed_search(
    model: &SeededContextModel,
    scheme: crate::procedural::WeightScheme,
    base_seed: u64,
    candidates: usize,
) -> Result<crate::procedural::SeedApproximationReport, String> {
    validate_model(model)?;
    let mut target = Vec::with_capacity(
        model
            .context_buckets
            .saturating_mul(model.vocabulary.len())
            .saturating_mul(model.rank),
    );
    for context in 0..model.context_buckets {
        for output in 0..model.vocabulary.len() {
            for basis in 0..model.rank {
                target.push(generated_trit(model.seed, context, output, basis) as f32);
            }
        }
    }
    crate::procedural::approximate_target_with_seed_search(
        model.context_buckets.saturating_mul(model.vocabulary.len()),
        model.rank,
        &target,
        scheme,
        base_seed,
        candidates,
    )
}

/// Diagnostic: compare procedural seed-generation families against the model's actual readout basis.
/// Bounded deterministic probe (not training): reports MSE/payload tradeoffs on a real model-shaped target.
pub fn compare_model_readout_basis_approximation_schemes(
    model: &SeededContextModel,
    candidates: usize,
    base_seed: u64,
) -> Result<crate::procedural::SchemeApproximationComparison, String> {
    validate_model(model)?;
    let mut target = Vec::with_capacity(
        model
            .context_buckets
            .saturating_mul(model.vocabulary.len())
            .saturating_mul(model.rank),
    );
    for context in 0..model.context_buckets {
        for output in 0..model.vocabulary.len() {
            for basis in 0..model.rank {
                target.push(generated_trit(model.seed, context, output, basis) as f32);
            }
        }
    }
    crate::procedural::compare_approximation_schemes_for_target(
        model.context_buckets.saturating_mul(model.vocabulary.len()),
        model.rank,
        &target,
        candidates,
        base_seed,
    )
}

/// Diagnostic: compute hidden->basis projection features using row-block reconstruction.
/// Same math as the recurrent readout projection, but materializes projection rows in blocks.
/// Opt-in compute-for-memory reference path (not wired into the forward pass).
pub fn projection_basis_features_with_row_block(
    model: &SeededContextModel,
    hidden: &[f32],
    row_block: usize,
) -> Result<Vec<f32>, String> {
    validate_model(model)?;
    let hidden_dim = model.recurrent.as_ref().map(|r| r.hidden_dim).unwrap_or(0);
    if hidden_dim == 0 {
        return Err("Model has no hidden-to-basis projection (hidden_dim == 0).".into());
    }
    if hidden.len() != hidden_dim {
        return Err(format!(
            "Hidden length {} does not match model hidden_dim {}.",
            hidden.len(),
            hidden_dim
        ));
    }
    let recipe = ReadoutTensorRecipe::new(
        model.seed ^ RNN_PROJECTION_SEED_SALT,
        hidden_dim,
        model.rank,
        1,
    );
    let normalization = (hidden_dim as f32).sqrt().recip();
    let mut features = vec![0.0_f32; model.rank];
    let mut row_start = 0usize;
    let row_block = row_block.max(1);
    while row_start < hidden_dim {
        let row_count = row_block.min(hidden_dim - row_start);
        let block = recipe.materialize_row_block(row_start, row_count);
        for (local, unit) in (row_start..row_start + row_count).enumerate() {
            let activation = hidden[unit] * normalization;
            let off = local * model.rank;
            for basis in 0..model.rank {
                features[basis] += activation * block[off + basis];
            }
        }
        row_start += row_count;
    }
    Ok(features)
}

/// Diagnostic: compute hidden->basis projection features on-the-fly (reference).
pub fn projection_basis_features_on_the_fly(
    model: &SeededContextModel,
    hidden: &[f32],
) -> Result<Vec<f32>, String> {
    validate_model(model)?;
    let hidden_dim = model.recurrent.as_ref().map(|r| r.hidden_dim).unwrap_or(0);
    if hidden_dim == 0 {
        return Err("Model has no hidden-to-basis projection (hidden_dim == 0).".into());
    }
    if hidden.len() != hidden_dim {
        return Err(format!(
            "Hidden length {} does not match model hidden_dim {}.",
            hidden.len(),
            hidden_dim
        ));
    }
    let normalization = (hidden_dim as f32).sqrt().recip();
    let mut features = vec![0.0_f32; model.rank];
    for basis in 0..model.rank {
        let mut sum = 0.0_f32;
        for (unit, activation) in hidden.iter().copied().enumerate() {
            sum += activation
                * generated_trit(model.seed ^ RNN_PROJECTION_SEED_SALT, unit, basis, 0) as f32
                * normalization;
        }
        features[basis] = sum;
    }
    Ok(features)
}

#[derive(Debug, Clone)]
pub struct ProjectionRowBlockBenchmark {
    pub hidden_dim: usize,
    pub rank: usize,
    pub row_block: usize,
    pub row_block_payload_bytes: usize,
    pub dense_projection_f32_payload_bytes: usize,
    pub on_the_fly_elapsed: std::time::Duration,
    pub row_block_elapsed: std::time::Duration,
    pub max_difference: f32,
}

/// Diagnostic: compare on-the-fly vs row-block hidden->basis projection feature computation.
pub fn benchmark_projection_basis_row_block(
    model: &SeededContextModel,
    row_block: usize,
) -> Result<ProjectionRowBlockBenchmark, String> {
    validate_model(model)?;
    let hidden_dim = model.recurrent.as_ref().map(|r| r.hidden_dim).unwrap_or(0);
    if hidden_dim == 0 {
        return Err("Model has no hidden-to-basis projection (hidden_dim == 0).".into());
    }
    let hidden = (0..hidden_dim)
        .map(|i| ((i as f32 * 0.13).sin() * 0.5) + 0.1)
        .collect::<Vec<_>>();
    let row_block = row_block.max(1).min(hidden_dim);

    let start = std::time::Instant::now();
    let on_the_fly = projection_basis_features_on_the_fly(model, &hidden)?;
    let on_the_fly_elapsed = start.elapsed();

    let start = std::time::Instant::now();
    let blocked = projection_basis_features_with_row_block(model, &hidden, row_block)?;
    let row_block_elapsed = start.elapsed();

    let max_difference = on_the_fly
        .iter()
        .zip(&blocked)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    Ok(ProjectionRowBlockBenchmark {
        hidden_dim,
        rank: model.rank,
        row_block,
        row_block_payload_bytes: row_block
            .saturating_mul(model.rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        dense_projection_f32_payload_bytes: hidden_dim
            .saturating_mul(model.rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        on_the_fly_elapsed,
        row_block_elapsed,
        max_difference,
    })
}

#[derive(Debug, Clone)]
pub struct RecurrentProjectionRowBlockReadoutBenchmark {
    pub hidden_dim: usize,
    pub rank: usize,
    pub context_buckets_evaluated: usize,
    pub row_block: usize,
    pub row_block_payload_bytes: usize,
    pub dense_projection_f32_payload_bytes: usize,
    pub on_the_fly_elapsed: std::time::Duration,
    pub row_block_elapsed: std::time::Duration,
    pub max_probability_difference: f32,
}

/// Diagnostic: compare recurrent readout probabilities when hidden->basis projection is
/// materialized on-the-fly (default math) vs in row blocks (compute-for-memory reference).
pub fn benchmark_recurrent_projection_row_block_readout(
    model: &SeededContextModel,
    row_block: usize,
    contexts: usize,
) -> Result<RecurrentProjectionRowBlockReadoutBenchmark, String> {
    validate_model(model)?;
    let hidden_dim = model
        .recurrent
        .as_ref()
        .map(|r| r.hidden_dim)
        .ok_or_else(|| "Model has no hidden-to-basis projection (hidden_dim == 0).".to_string())?;
    let hidden = (0..hidden_dim)
        .map(|i| ((i as f32 * 0.13).sin() * 0.5) + 0.1)
        .collect::<Vec<_>>();
    let row_block = row_block.max(1).min(hidden_dim);
    let contexts = contexts.max(1).min(model.context_buckets.max(1));
    let mut max_probability_difference = 0.0_f32;

    let start = std::time::Instant::now();
    let mut on_the_fly_probs = Vec::with_capacity(contexts);
    for context_bucket in 0..contexts {
        let mut logits = recurrent_readout_logits(model, context_bucket, &hidden, None);
        let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for logit in &mut logits {
            *logit = (*logit - maximum).exp();
            total += *logit;
        }
        for p in &mut logits {
            *p /= total;
        }
        on_the_fly_probs.push(logits);
    }
    let on_the_fly_elapsed = start.elapsed();

    let start = std::time::Instant::now();
    let mut row_block_probs = Vec::with_capacity(contexts);
    for context_bucket in 0..contexts {
        row_block_probs.push(recurrent_probabilities_with_projection_row_block(
            model,
            context_bucket,
            &hidden,
            row_block,
        )?);
    }
    let row_block_elapsed = start.elapsed();

    for (a, b) in on_the_fly_probs
        .iter()
        .flatten()
        .zip(row_block_probs.iter().flatten())
    {
        max_probability_difference = max_probability_difference.max((a - b).abs());
    }

    Ok(RecurrentProjectionRowBlockReadoutBenchmark {
        hidden_dim,
        rank: model.rank,
        context_buckets_evaluated: contexts,
        row_block,
        row_block_payload_bytes: row_block
            .saturating_mul(model.rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        dense_projection_f32_payload_bytes: hidden_dim
            .saturating_mul(model.rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        on_the_fly_elapsed,
        row_block_elapsed,
        max_probability_difference,
    })
}

/// Diagnostic: compare procedural seed-generation families against the model's hidden-to-basis projection tensor.
/// Only available when the model has a recurrent hidden state (hidden_dim > 0).
pub fn compare_model_projection_basis_approximation_schemes(
    model: &SeededContextModel,
    candidates: usize,
    base_seed: u64,
) -> Result<crate::procedural::SchemeApproximationComparison, String> {
    validate_model(model)?;
    let hidden_dim = model.recurrent.as_ref().map(|r| r.hidden_dim).unwrap_or(0);
    if hidden_dim == 0 {
        return Err("Model has no hidden-to-basis projection (hidden_dim == 0).".into());
    }
    let mut target = Vec::with_capacity(hidden_dim.saturating_mul(model.rank));
    for unit in 0..hidden_dim {
        for basis in 0..model.rank {
            target
                .push(generated_trit(model.seed ^ RNN_PROJECTION_SEED_SALT, unit, basis, 0) as f32);
        }
    }
    crate::procedural::compare_approximation_schemes_for_target(
        hidden_dim, model.rank, &target, candidates, base_seed,
    )
}

/// Diagnostic: compare procedural seed-generation families against any named manifest entry's
/// reconstructed target tensor. Generic model-shaped probe (read-only, not training).
pub fn compare_model_manifest_entry_approximation_schemes(
    model: &SeededContextModel,
    entry_name: &str,
    candidates: usize,
    base_seed: u64,
) -> Result<crate::procedural::SchemeApproximationComparison, String> {
    validate_model(model)?;
    let manifest = model.procedural_manifest();
    let entry = manifest
        .entries
        .iter()
        .find(|entry| entry.name == entry_name)
        .ok_or_else(|| format!("No procedural manifest entry named '{entry_name}'."))?;
    let (rows, width) = entry.kind.reconstruction_shape();
    let mut target = Vec::with_capacity(rows.saturating_mul(width));
    let mut row_start = 0usize;
    while row_start < rows {
        let row_count = (rows - row_start).min(64).max(1);
        let block = entry.kind.materialize_row_block_f32(row_start, row_count);
        target.extend_from_slice(&block);
        row_start += row_count;
        if rows == 0 {
            break;
        }
    }
    crate::procedural::compare_approximation_schemes_for_target(
        rows, width, &target, candidates, base_seed,
    )
}

/// Diagnostic: compare default vs row-block readout generation for a non-recurrent model.
/// Behavior-preserving opt-in compute-for-memory measurement.
pub fn benchmark_readout_row_block_generation(
    model: &SeededContextModel,
    prompt: &str,
    max_characters: usize,
    temperature: f32,
    sampling_seed: u64,
    row_block: usize,
) -> Result<ReadoutRowBlockGenerationBenchmark, String> {
    if model.recurrent.is_some() {
        return Err(
            "Row-block readout generation benchmark currently supports non-recurrent models only."
                .into(),
        );
    }
    validate_model(model)?;
    let recipe = ReadoutTensorRecipe::new(
        model.seed,
        model.context_buckets,
        model.vocabulary.len(),
        model.rank,
    );
    let plan = ReconstructionPlan::for_readout_row_block(recipe, row_block.max(1));
    let row_block_payload_bytes = plan
        .row_block
        .saturating_mul(recipe.output_width())
        .saturating_mul(std::mem::size_of::<f32>());

    let start = std::time::Instant::now();
    let default_output = generate_text(model, prompt, max_characters, temperature, sampling_seed)?;
    let default_elapsed = start.elapsed();

    let start = std::time::Instant::now();
    let blocked_output = generate_text_with_readout_row_block(
        model,
        prompt,
        max_characters,
        temperature,
        sampling_seed,
        plan.row_block,
    )?;
    let row_block_elapsed = start.elapsed();

    Ok(ReadoutRowBlockGenerationBenchmark {
        row_block: plan.row_block,
        max_characters,
        default_elapsed,
        row_block_elapsed,
        output_matches: default_output == blocked_output,
        row_block_payload_bytes,
        dense_basis_f32_payload_bytes: recipe.dense_f32_equivalent_bytes(),
    })
}

/// Diagnostic: compare on-the-fly readout probabilities vs row-block reconstructed
/// probabilities for the model's actual readout tensor. Behavior-preserving reference
/// path for compute-for-memory tradeoff measurement.
///
/// The row-block pass amortizes one materialized block across contexts in that block.
pub fn benchmark_readout_row_block_evaluation(
    model: &SeededContextModel,
    row_block: usize,
    max_contexts: usize,
) -> Result<ReadoutRowBlockEvaluationReport, String> {
    let contexts_evaluated = model.context_buckets.min(max_contexts.max(1));
    let row_block = row_block.max(1).min(model.context_buckets.max(1));
    let recipe = ReadoutTensorRecipe::new(
        model.seed,
        model.context_buckets,
        model.vocabulary.len(),
        model.rank,
    );
    let plan = ReconstructionPlan::for_readout_row_block(recipe, row_block);
    let row_block_payload_bytes = plan
        .row_block
        .saturating_mul(recipe.output_width())
        .saturating_mul(std::mem::size_of::<f32>());

    let start = std::time::Instant::now();
    let mut on_the_fly = Vec::with_capacity(contexts_evaluated);
    for context in 0..contexts_evaluated {
        on_the_fly.push(probabilities(model, context));
    }
    let on_the_fly_elapsed = start.elapsed();

    let start = std::time::Instant::now();
    let mut blocked = Vec::with_capacity(contexts_evaluated);
    let mut block_start = 0usize;
    while block_start < contexts_evaluated {
        let block_count = plan.row_block.min(contexts_evaluated - block_start);
        let block = recipe.materialize_row_block(block_start, block_count);
        let row_width = recipe.output_width();
        for context in block_start..(block_start + block_count) {
            let row_in_block = context - block_start;
            let row_offset = row_in_block * row_width;
            let mut logits = model.bias.clone();
            for (output, logit) in logits.iter_mut().enumerate() {
                for basis in 0..model.rank {
                    let weight = block[row_offset + output * model.rank + basis];
                    *logit += model.coefficients[context * model.rank + basis] * weight;
                }
            }
            let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0_f32;
            for logit in &mut logits {
                *logit = (*logit - maximum).exp();
                total += *logit;
            }
            for probability in &mut logits {
                *probability /= total;
            }
            blocked.push(logits);
        }
        block_start += block_count;
    }
    let row_block_elapsed = start.elapsed();

    let mut max_probability_difference = 0.0_f32;
    for (lhs, rhs) in on_the_fly.iter().zip(&blocked) {
        for (l, r) in lhs.iter().zip(rhs) {
            max_probability_difference = max_probability_difference.max((l - r).abs());
        }
    }

    Ok(ReadoutRowBlockEvaluationReport {
        context_buckets: model.context_buckets,
        vocabulary_size: model.vocabulary.len(),
        rank: model.rank,
        row_block: plan.row_block,
        contexts_evaluated,
        max_probability_difference,
        on_the_fly_elapsed,
        row_block_elapsed,
        row_block_payload_bytes,
        dense_basis_f32_payload_bytes: recipe.dense_f32_equivalent_bytes(),
        seed_payload_bytes: recipe.seed_payload_bytes(),
    })
}

/// Budgeted/procedural readout logits for one context bucket, reconstructed in row blocks.
///
/// Same math as `probabilities()` but materializes readout rows via `ReadoutTensorRecipe`
/// row-block reconstruction (compute-for-memory tradeoff). This is a diagnostic/reference
/// path; it does not change model behavior.
pub fn probabilities_with_readout_row_block(
    model: &SeededContextModel,
    context: usize,
    row_block: usize,
) -> Result<Vec<f32>, String> {
    if context >= model.context_buckets {
        return Err(format!(
            "Context bucket {} out of range ({} buckets).",
            context, model.context_buckets
        ));
    }
    let recipe = ReadoutTensorRecipe::new(
        model.seed,
        model.context_buckets,
        model.vocabulary.len(),
        model.rank,
    );
    let plan = ReconstructionPlan::for_readout_row_block(recipe, row_block.max(1));
    let block_start = (context / plan.row_block) * plan.row_block;
    let block_count = (plan.row_block).min(model.context_buckets.saturating_sub(block_start));
    let block = recipe.materialize_row_block(block_start, block_count);
    let row_in_block = context - block_start;
    let row_width = recipe.output_width();
    let row_offset = row_in_block * row_width;

    let mut logits = model.bias.clone();
    for (output, logit) in logits.iter_mut().enumerate() {
        for basis in 0..model.rank {
            let weight = block[row_offset + output * model.rank + basis];
            *logit += model.coefficients[context * model.rank + basis] * weight;
        }
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for logit in &mut logits {
        *logit = (*logit - maximum).exp();
        total += *logit;
    }
    for probability in &mut logits {
        *probability /= total;
    }
    Ok(logits)
}

pub(crate) fn generated_trit(seed: u64, context: usize, output: usize, basis: usize) -> i8 {
    let key = seed
        ^ (context as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (output as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (basis as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    WeightScheme::BalancedTernary.decode_mixed(mix64(key))
}

/// Save a compact, versioned checkpoint containing context, readout, and optional recurrent state.
pub fn save_checkpoint(path: &Path, model: &SeededContextModel) -> Result<(), String> {
    let bytes = encode_checkpoint(model)?;
    fs::write(path, bytes).map_err(|error| format!("Could not save checkpoint: {error}"))
}

/// Save an immutable numbered checkpoint beside `base_path`, never replacing an earlier version.
pub fn save_versioned_checkpoint(
    base_path: &Path,
    model: &SeededContextModel,
) -> Result<PathBuf, String> {
    let bytes = encode_checkpoint(model)?;
    for _ in 0..MAX_VERSIONED_CHECKPOINTS {
        let versions = versioned_checkpoint_paths(base_path)?;
        let next_version = versions
            .last()
            .map_or(1, |(version, _)| version.saturating_add(1));
        if next_version > MAX_VERSIONED_CHECKPOINTS {
            return Err("Persistent snapshot version limit reached (10,000 files).".into());
        }
        let path = versioned_checkpoint_path(base_path, next_version)?;
        let mut file = match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("Could not create versioned snapshot: {error}")),
        };
        if let Err(error) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&path);
            return Err(format!("Could not write versioned snapshot: {error}"));
        }
        return Ok(path);
    }
    Err("Could not allocate a unique versioned snapshot path.".into())
}

/// Load the highest numbered checkpoint associated with `base_path`.
pub fn load_latest_versioned_checkpoint(
    base_path: &Path,
) -> Result<(PathBuf, SeededContextModel), String> {
    let (_, path) = versioned_checkpoint_paths(base_path)?
        .pop()
        .ok_or_else(|| {
            "No persistent snapshot versions were found for that base path.".to_string()
        })?;
    let model = load_checkpoint(&path)?;
    Ok((path, model))
}

fn seeded_tanh_rnn_projection_checkpoint_value(projection: &SeededTanhRnnProjection) -> Value {
    json!({
        "generator_version": projection.generator_version,
        "seed": projection.seed,
        "residual_rank": projection.residual_rank,
        "input_left": projection.input_left,
        "input_right": projection.input_right,
        "recurrent_left": projection.recurrent_left,
        "recurrent_right": projection.recurrent_right,
    })
}

fn tokenizer_checkpoint_value(tokenizer: &BpeTokenizer) -> Value {
    json!({
        "vocabulary": tokenizer.vocabulary(),
        "base_vocabulary_size": tokenizer.base_vocabulary_size(),
        "merges": tokenizer.merges(),
    })
}

fn parse_tokenizer_checkpoint(value: &Value) -> Result<BpeTokenizer, String> {
    let vocabulary = value
        .get("vocabulary")
        .and_then(Value::as_array)
        .ok_or_else(|| "Checkpoint BPE vocabulary is missing.".to_string())?
        .iter()
        .map(|token| {
            token
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| "Checkpoint BPE vocabulary contains a non-text token.".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let base_vocabulary_size = value
        .get("base_vocabulary_size")
        .and_then(Value::as_u64)
        .and_then(|size| usize::try_from(size).ok())
        .ok_or_else(|| "Checkpoint BPE base vocabulary size is missing or invalid.".to_string())?;
    let merges = value
        .get("merges")
        .and_then(Value::as_array)
        .ok_or_else(|| "Checkpoint BPE merge table is missing.".to_string())?
        .iter()
        .map(|merge| {
            let pair = merge
                .as_array()
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| "Checkpoint BPE merge entry is malformed.".to_string())?;
            let left = pair[0]
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .ok_or_else(|| "Checkpoint BPE merge ID is invalid.".to_string())?;
            let right = pair[1]
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .ok_or_else(|| "Checkpoint BPE merge ID is invalid.".to_string())?;
            Ok((left, right))
        })
        .collect::<Result<Vec<_>, String>>()?;
    BpeTokenizer::from_parts(vocabulary, base_vocabulary_size, merges)
}

fn encode_checkpoint(model: &SeededContextModel) -> Result<Vec<u8>, String> {
    validate_model(model)?;
    let value = json!({
        "format": "synthexis-keimkern-seeded-context",
        "version": 34,
        "seed": model.seed,
        "rank": model.rank,
        "context_length": model.context_length,
        "context_buckets": model.context_buckets,
        "vocabulary": model.vocabulary,
        "tokenizer": model.tokenizer.as_ref().map(tokenizer_checkpoint_value),
        "coefficients": model.coefficients,
        "bias": model.bias,
        "ttt_e2e": model.ttt_e2e,
        "media_projectors": model.media_projectors.as_ref().map(|projectors| json!({
            "embedding_dim": projectors.embedding_dim,
            "image": projectors.image,
            "audio": projectors.audio,
            "video": projectors.video,
        })),
        "recurrent": model.recurrent.as_ref().map(|mixer| json!({
            "mixer_kind": recurrent_mixer_kind_name(mixer.mixer_kind),
            "embedding_dim": mixer.embedding_dim,
            "hidden_dim": mixer.hidden_dim,
            "embeddings": mixer.embeddings,
            "input_weights": mixer.input_weights,
            "recurrent_weights": mixer.recurrent_weights,
            "seeded_tanh_projection": mixer.seeded_tanh_projection.as_ref().map(seeded_tanh_rnn_projection_checkpoint_value),
            "hidden_bias": mixer.hidden_bias,
            "liv": mixer.liv.as_ref().map(|liv| json!({
                "input_projection": liv.input_projection,
                "convolution_width": liv.convolution_width,
                "convolution_weights": liv.convolution_weights,
                "output_projection": liv.output_projection,
            })),
            "gated_delta": mixer.gated_delta.as_ref().map(|gated_delta| json!({
                "embedding_dim": gated_delta.embedding_dim,
                "hidden_dim": gated_delta.hidden_dim,
                "qk_l2_normalization": gated_delta.qk_l2_normalization,
                "qkv_projection": gated_delta.qkv_projection,
                "qkv_bias": gated_delta.qkv_bias,
                "alpha_projection": gated_delta.alpha_projection,
                "alpha_bias": gated_delta.alpha_bias,
                "beta_projection": gated_delta.beta_projection,
                "beta_bias": gated_delta.beta_bias,
            })),
            "state_matrix": mixer.state_matrix.as_ref().map(state_matrix_checkpoint_value),
            "ttt_hidden_state": mixer.ttt_hidden_state.as_ref().map(ttt_hidden_state_checkpoint_value),
            "rosa_recurrence": mixer.rosa.as_ref().map(rosa_checkpoint_value),
            "jepa_predictor": mixer.jepa.as_ref().map(jepa_checkpoint_value),
            "jepa_ema_predictor": mixer.jepa_ema.as_ref().map(jepa_checkpoint_value),
            "titans": mixer.titans.as_ref().map(titans_checkpoint_value),
            "rma": mixer.rma.as_ref().map(rma_checkpoint_value),
            "additional_layers": mixer.additional_layers.iter().map(|layer| json!({
                "mixer_kind": recurrent_mixer_kind_name(layer.mixer_kind),
                "input_dim": layer.input_dim,
                "hidden_dim": layer.hidden_dim,
                "input_weights": layer.input_weights,
                "recurrent_weights": layer.recurrent_weights,
                "seeded_tanh_projection": layer.seeded_tanh_projection.as_ref().map(seeded_tanh_rnn_projection_checkpoint_value),
                "hidden_bias": layer.hidden_bias,
                "liv": layer.liv.as_ref().map(|liv| json!({
                    "input_projection": liv.input_projection,
                    "convolution_width": liv.convolution_width,
                    "convolution_weights": liv.convolution_weights,
                    "output_projection": liv.output_projection,
                })),
                "gated_delta": layer.gated_delta.as_ref().map(|gated_delta| json!({
                    "embedding_dim": gated_delta.embedding_dim,
                    "hidden_dim": gated_delta.hidden_dim,
                    "qk_l2_normalization": gated_delta.qk_l2_normalization,
                    "qkv_projection": gated_delta.qkv_projection,
                    "qkv_bias": gated_delta.qkv_bias,
                    "alpha_projection": gated_delta.alpha_projection,
                    "alpha_bias": gated_delta.alpha_bias,
                    "beta_projection": gated_delta.beta_projection,
                    "beta_bias": gated_delta.beta_bias,
                })),
                "state_matrix": layer.state_matrix.as_ref().map(state_matrix_checkpoint_value),
                "ttt_hidden_state": layer.ttt_hidden_state.as_ref().map(ttt_hidden_state_checkpoint_value),
                "rosa_recurrence": layer.rosa.as_ref().map(rosa_checkpoint_value),
                "jepa_predictor": layer.jepa.as_ref().map(jepa_checkpoint_value),
                "jepa_ema_predictor": layer.jepa_ema.as_ref().map(jepa_checkpoint_value),
                "titans": layer.titans.as_ref().map(titans_checkpoint_value),
                "rma": layer.rma.as_ref().map(rma_checkpoint_value),
            })).collect::<Vec<_>>(),
            "adapter": mixer.adapter.as_ref().map(|adapter| json!({
                "rank": adapter.rank,
                "seed_count": adapter.seed_count,
                "input_width": adapter.input_width,
                "output_width": adapter.output_width,
                "initialization_seed": adapter.initialization_seed,
                "input_factors": adapter.input_factors,
                "output_factors": adapter.output_factors,
            })),
            "moslora_adapter": mixer.moslora_adapter.as_ref().map(|adapter| json!({
                "rank": adapter.rank,
                "alpha": adapter.alpha,
                "input_width": adapter.input_width,
                "output_width": adapter.output_width,
                "initialization_seed": adapter.initialization_seed,
                "input_factors": adapter.input_factors,
                "mixer": adapter.mixer,
                "output_factors": adapter.output_factors,
            })),
            "rosa_adapter": mixer.rosa_adapter.as_ref().map(|adapter| json!({
                "embedding_zero": adapter.embedding_zero,
                "embedding_one": adapter.embedding_one,
                "input_gradient_tau_micros": adapter.input_gradient_tau_micros,
            })),
            "sulora_stack_position": mixer.sulora_stack_position,
            "sulora_adapter": mixer.sulora_adapter.as_ref().map(|adapter| json!({
                "rank": adapter.rank,
                "expert_count": adapter.expert_count,
                "alpha": adapter.alpha,
                "input_width": adapter.input_width,
                "output_width": adapter.output_width,
                "initialization_seed": adapter.initialization_seed,
                "input_basis": adapter.input_basis,
                "subspaces": adapter.subspaces,
                "router": adapter.router,
            })),
            "adapter_order": mixer.adapter_order.iter().map(|kind| match kind {
                PostStackAdapterKind::SeededLegacy => "seeded_legacy",
                PostStackAdapterKind::Rosa => "rosa",
                PostStackAdapterKind::MosLora => "moslora",
                PostStackAdapterKind::SuLora => "sulora",
            }).collect::<Vec<_>>(),
        })),
    });
    let bytes = serde_json::to_vec_pretty(&value)
        .map_err(|error| format!("Could not encode model checkpoint: {error}"))?;
    if bytes.len() > MAX_CHECKPOINT_BYTES {
        return Err("Checkpoint exceeds the 256 KiB safety limit.".to_string());
    }
    Ok(bytes)
}

fn recurrent_mixer_kind_name(kind: RunnableMixerKind) -> &'static str {
    match kind {
        RunnableMixerKind::TanhRnn => "tanh_rnn",
        RunnableMixerKind::LivConvolution => "liv_convolution",
        RunnableMixerKind::GatedDeltaNet => "gated_delta_net",
        RunnableMixerKind::StateMatrix => "state_matrix_v1",
        RunnableMixerKind::TttE2eHiddenState => "ttt_e2e_hidden_state",
        RunnableMixerKind::Rosa => "rosa_recurrence",
        RunnableMixerKind::JepaPredictor => "jepa_predictor",
        RunnableMixerKind::Titans => "titans",
        RunnableMixerKind::Rma => "rma",
    }
}

fn jepa_checkpoint_value(predictor: &StatePredictor) -> Value {
    json!({
        "state_dim": predictor.state_dim,
        "input_dim": predictor.input_dim,
        "hid": predictor.hid,
        "residual": predictor.residual,
        "w1": predictor.w1,
        "b1": predictor.b1,
        "w2": predictor.w2,
        "b2": predictor.b2,
    })
}

/// Titans checkpoint component: structured config + flat params for
/// inspection, plus the module's exact state bytes (seed, online momentum/
/// EMA/counters) so the seeded base and online state round-trip exactly.
fn titans_checkpoint_value(titans: &TitansMemory) -> Value {
    let config = titans.config();
    json!({
        "dim": config.dim,
        "mem_hidden": config.mem_hidden,
        "rank": config.rank,
        "persistent_tokens": config.persistent_tokens,
        "mode": config.mode.label(),
        "surprise_threshold": config.surprise_threshold,
        "gate_frac": config.gate_frac,
        "write_enabled": config.write_enabled,
        "params": titans.params_flat(),
        "state": titans.to_bytes(),
    })
}

/// RMA checkpoint component: structured config + flat params, plus exact
/// state bytes (seed, slot contents, usage, controller) for round-trip.
fn rma_checkpoint_value(rma: &RmaMixer) -> Value {
    let config = rma.config();
    json!({
        "dim": config.dim,
        "slots": config.slots,
        "write_enabled": config.write_enabled,
        "params": rma.params_flat(),
        "state": rma.to_bytes(),
    })
}

fn rosa_checkpoint_value(rosa: &RosaInspiredAdapter) -> Value {
    json!({
        "embedding_zero": rosa.embedding_zero,
        "embedding_one": rosa.embedding_one,
        "input_gradient_tau_micros": rosa.input_gradient_tau_micros,
    })
}

fn state_matrix_checkpoint_value(state_matrix: &StateMatrixMixer) -> Value {
    json!({
        "input_dim": state_matrix.input_dim,
        "hidden_dim": state_matrix.hidden_dim,
        "state_dim": state_matrix.state_dim,
        "key_projection": state_matrix.key_projection,
        "key_bias": state_matrix.key_bias,
        "value_projection": state_matrix.value_projection,
        "value_bias": state_matrix.value_bias,
        "query_projection": state_matrix.query_projection,
        "query_bias": state_matrix.query_bias,
        "row_retention_projection": state_matrix.row_retention_projection,
        "row_retention_bias": state_matrix.row_retention_bias,
        "column_retention_projection": state_matrix.column_retention_projection,
        "column_retention_bias": state_matrix.column_retention_bias,
        "write_projection": state_matrix.write_projection,
        "write_bias": state_matrix.write_bias,
        "initial_state": state_matrix.initial_state,
        "readout_projection": state_matrix.readout_projection,
        "skip_projection": state_matrix.skip_projection,
        "output_bias": state_matrix.output_bias,
    })
}

fn ttt_hidden_state_checkpoint_value(ttt: &TttHiddenStateMixer) -> Value {
    json!({
        "input_dim": ttt.input_dim,
        "hidden_dim": ttt.hidden_dim,
        "inner_learning_rate_micros": ttt.config.inner_learning_rate_micros,
        "learned_inner_learning_rate": ttt.inner_learning_rate,
        "qkv_projection": ttt.qkv_projection,
        "qkv_bias": ttt.qkv_bias,
        "decay_projection": ttt.decay_projection,
        "decay_bias": ttt.decay_bias,
        "update_projection": ttt.update_projection,
        "update_bias": ttt.update_bias,
        "initial_state": ttt.initial_state,
    })
}

fn versioned_checkpoint_paths(base_path: &Path) -> Result<Vec<(usize, PathBuf)>, String> {
    let base_name = base_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "Provide a valid checkpoint base filename.".to_string())?;
    let parent = checkpoint_parent(base_path);
    let entries = fs::read_dir(parent)
        .map_err(|error| format!("Could not scan checkpoint folder: {error}"))?;
    let mut versions = Vec::new();
    for (index, entry) in entries.enumerate() {
        if index >= MAX_VERSION_SCAN_ENTRIES {
            return Err("Checkpoint folder exceeds the 20,000-entry scan limit.".into());
        }
        let entry = entry.map_err(|error| format!("Could not scan checkpoint folder: {error}"))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(version) = checkpoint_version_number(base_path, base_name, name) else {
            continue;
        };
        let file_type = entry
            .file_type()
            .map_err(|error| format!("Could not inspect checkpoint version: {error}"))?;
        if file_type.is_symlink() || !file_type.is_file() {
            return Err("Checkpoint versions must be regular files, not links or folders.".into());
        }
        versions.push((version, entry.path()));
    }
    versions.sort_by_key(|(version, _)| *version);
    Ok(versions)
}

fn checkpoint_version_number(base_path: &Path, base_name: &str, candidate: &str) -> Option<usize> {
    if candidate == base_name {
        return Some(1);
    }
    let version_text =
        if let Some(extension) = base_path.extension().and_then(|value| value.to_str()) {
            let stem = base_path.file_stem()?.to_str()?;
            let without_extension = candidate.strip_suffix(&format!(".{extension}"))?;
            without_extension.strip_prefix(&format!("{stem}.v"))?
        } else {
            candidate.strip_prefix(&format!("{base_name}.v"))?
        };
    let version = version_text.parse::<usize>().ok()?;
    (2..=MAX_VERSIONED_CHECKPOINTS)
        .contains(&version)
        .then_some(version)
}

fn versioned_checkpoint_path(base_path: &Path, version: usize) -> Result<PathBuf, String> {
    if version == 1 {
        return Ok(base_path.to_path_buf());
    }
    let base_name = base_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "Provide a valid checkpoint base filename.".to_string())?;
    let file_name = if let Some(extension) = base_path.extension().and_then(|value| value.to_str())
    {
        let stem = base_path
            .file_stem()
            .and_then(|value| value.to_str())
            .ok_or_else(|| "Provide a valid checkpoint base filename.".to_string())?;
        format!("{stem}.v{version}.{extension}")
    } else {
        format!("{base_name}.v{version}")
    };
    Ok(checkpoint_parent(base_path).join(file_name))
}

fn checkpoint_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn contains_legacy_standalone_rwkv(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().any(|(key, child)| {
            (key == "rwkv7" && !child.is_null())
                || (key == "mixer_kind" && child.as_str() == Some("rwkv7_fast_weight"))
                || contains_legacy_standalone_rwkv(child)
        }),
        Value::Array(values) => values.iter().any(contains_legacy_standalone_rwkv),
        _ => false,
    }
}

/// Load a small JSON checkpoint. Version-1 bigram files migrate to a one-character context
/// whose coefficient rows remain indexed by vocabulary ID; v2 files remain hash-context models.
pub fn load_checkpoint(path: &Path) -> Result<SeededContextModel, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|error| format!("Could not open checkpoint: {error}"))?
        .take((MAX_CHECKPOINT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read checkpoint: {error}"))?;
    if bytes.len() > MAX_CHECKPOINT_BYTES {
        return Err("Checkpoint exceeds the 256 KiB safety limit.".to_string());
    }
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("Checkpoint is not valid JSON: {error}"))?;
    if contains_legacy_standalone_rwkv(&value) {
        return Err("This checkpoint contains a standalone RWKV-7 layer, which is no longer part of the application and cannot be loaded. Non-RWKV legacy checkpoints remain supported.".into());
    }
    let format = value.get("format").and_then(Value::as_str);
    let version = value.get("version").and_then(Value::as_u64);
    let is_legacy_bigram = format == Some("synthexis-keimkern-seeded-bigram") && version == Some(1);
    let is_context_v2 = format == Some("synthexis-keimkern-seeded-context") && version == Some(2);
    let is_context_v3 = format == Some("synthexis-keimkern-seeded-context") && version == Some(3);
    let is_context_v4 = format == Some("synthexis-keimkern-seeded-context") && version == Some(4);
    let is_context_v5 = format == Some("synthexis-keimkern-seeded-context") && version == Some(5);
    let is_context_v6 = format == Some("synthexis-keimkern-seeded-context") && version == Some(6);
    let is_context_v7 = format == Some("synthexis-keimkern-seeded-context") && version == Some(7);
    let is_context_v8 = format == Some("synthexis-keimkern-seeded-context") && version == Some(8);
    let is_context_v9 = format == Some("synthexis-keimkern-seeded-context") && version == Some(9);
    let is_context_v10 = format == Some("synthexis-keimkern-seeded-context") && version == Some(10);
    let is_context_v11 = format == Some("synthexis-keimkern-seeded-context") && version == Some(11);
    let is_context_v12 = format == Some("synthexis-keimkern-seeded-context") && version == Some(12);
    let is_context_v13 = format == Some("synthexis-keimkern-seeded-context") && version == Some(13);
    let is_context_v14 = format == Some("synthexis-keimkern-seeded-context") && version == Some(14);
    let is_context_v15 = format == Some("synthexis-keimkern-seeded-context") && version == Some(15);
    let is_context_v16 = format == Some("synthexis-keimkern-seeded-context") && version == Some(16);
    let is_context_v18 = format == Some("synthexis-keimkern-seeded-context") && version == Some(18);
    let is_context_v19 = format == Some("synthexis-keimkern-seeded-context") && version == Some(19);
    let is_context_v20 = format == Some("synthexis-keimkern-seeded-context") && version == Some(20);
    let is_context_v21 = format == Some("synthexis-keimkern-seeded-context") && version == Some(21);
    let is_context_v22 = format == Some("synthexis-keimkern-seeded-context") && version == Some(22);
    let is_context_v23 = format == Some("synthexis-keimkern-seeded-context") && version == Some(23);
    let is_context_v24 = format == Some("synthexis-keimkern-seeded-context") && version == Some(24);
    let is_context_v25 = format == Some("synthexis-keimkern-seeded-context") && version == Some(25);
    let is_context_v26 = format == Some("synthexis-keimkern-seeded-context") && version == Some(26);
    let is_context_v27 = format == Some("synthexis-keimkern-seeded-context") && version == Some(27);
    let is_context_v29 = format == Some("synthexis-keimkern-seeded-context") && version == Some(29);
    let is_context_v30 = format == Some("synthexis-keimkern-seeded-context") && version == Some(30);
    let is_context_v34 = format == Some("synthexis-keimkern-seeded-context") && version == Some(34);
    let is_context_v33 = format == Some("synthexis-keimkern-seeded-context")
        && (version == Some(33) || is_context_v34);
    let is_context_v32 = format == Some("synthexis-keimkern-seeded-context")
        && (version == Some(32) || is_context_v33);
    let is_context_v31 = format == Some("synthexis-keimkern-seeded-context")
        && (version == Some(31) || is_context_v32);
    let is_context_v28 = format == Some("synthexis-keimkern-seeded-context")
        && (version == Some(28) || is_context_v29 || is_context_v30 || is_context_v31);
    let is_context_v17 = format == Some("synthexis-keimkern-seeded-context")
        && (version == Some(17)
            || is_context_v18
            || is_context_v19
            || is_context_v20
            || is_context_v21
            || is_context_v22
            || is_context_v23
            || is_context_v24
            || is_context_v25
            || is_context_v26
            || is_context_v27
            || is_context_v28);
    if !is_legacy_bigram
        && !is_context_v2
        && !is_context_v3
        && !is_context_v4
        && !is_context_v5
        && !is_context_v6
        && !is_context_v7
        && !is_context_v8
        && !is_context_v9
        && !is_context_v10
        && !is_context_v11
        && !is_context_v12
        && !is_context_v13
        && !is_context_v14
        && !is_context_v15
        && !is_context_v16
        && !is_context_v17
    {
        return Err("Unsupported checkpoint format or version.".to_string());
    }
    let seed = value
        .get("seed")
        .and_then(Value::as_u64)
        .ok_or_else(|| "Checkpoint seed is missing or invalid.".to_string())?;
    let rank = value
        .get("rank")
        .and_then(Value::as_u64)
        .and_then(|rank| usize::try_from(rank).ok())
        .ok_or_else(|| "Checkpoint rank is missing or invalid.".to_string())?;
    let vocabulary = value
        .get("vocabulary")
        .and_then(Value::as_array)
        .ok_or_else(|| "Checkpoint vocabulary is missing.".to_string())?
        .iter()
        .map(|token| {
            token
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| "Checkpoint vocabulary contains a non-text token.".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let coefficients = parse_float_array(value.get("coefficients"), "coefficients")?;
    let bias = parse_float_array(value.get("bias"), "bias")?;
    let (context_length, context_buckets) = if is_legacy_bigram {
        (1, vocabulary.len())
    } else {
        let context_length = value
            .get("context_length")
            .and_then(Value::as_u64)
            .and_then(|length| usize::try_from(length).ok())
            .ok_or_else(|| "Checkpoint context length is missing or invalid.".to_string())?;
        let context_buckets = value
            .get("context_buckets")
            .and_then(Value::as_u64)
            .and_then(|buckets| usize::try_from(buckets).ok())
            .ok_or_else(|| "Checkpoint context bucket count is missing or invalid.".to_string())?;
        (context_length, context_buckets)
    };
    let recurrent = if is_context_v3
        || is_context_v4
        || is_context_v5
        || is_context_v6
        || is_context_v7
        || is_context_v8
        || is_context_v9
        || is_context_v10
        || is_context_v11
        || is_context_v12
        || is_context_v13
        || is_context_v14
        || is_context_v15
        || is_context_v16
        || is_context_v17
    {
        match value.get("recurrent") {
            None | Some(Value::Null) => None,
            Some(recurrent) => Some(parse_recurrent_mixer(
                recurrent,
                is_context_v5
                    || is_context_v6
                    || is_context_v7
                    || is_context_v8
                    || is_context_v9
                    || is_context_v10
                    || is_context_v11
                    || is_context_v12
                    || is_context_v13
                    || is_context_v14
                    || is_context_v15
                    || is_context_v16
                    || is_context_v17,
                is_context_v7
                    || is_context_v8
                    || is_context_v9
                    || is_context_v10
                    || is_context_v11
                    || is_context_v12
                    || is_context_v13
                    || is_context_v14
                    || is_context_v15
                    || is_context_v16
                    || is_context_v17,
                is_context_v11
                    || is_context_v12
                    || is_context_v13
                    || is_context_v14
                    || is_context_v15
                    || is_context_v16
                    || is_context_v17,
                is_context_v13
                    || is_context_v14
                    || is_context_v15
                    || is_context_v16
                    || is_context_v17,
                is_context_v19
                    || is_context_v20
                    || is_context_v21
                    || is_context_v22
                    || is_context_v23
                    || is_context_v24
                    || is_context_v25
                    || is_context_v26
                    || is_context_v27
                    || is_context_v28,
                is_context_v21
                    || is_context_v22
                    || is_context_v23
                    || is_context_v24
                    || is_context_v25
                    || is_context_v26
                    || is_context_v27
                    || is_context_v28,
                is_context_v23
                    || is_context_v24
                    || is_context_v25
                    || is_context_v26
                    || is_context_v27
                    || is_context_v28,
                is_context_v25 || is_context_v26 || is_context_v27 || is_context_v28,
                is_context_v26 || is_context_v27 || is_context_v28,
                is_context_v27 || is_context_v28,
                is_context_v28,
                is_context_v29 || is_context_v30 || is_context_v31,
                is_context_v31,
                is_context_v33,
                is_context_v34,
            )?),
        }
    } else {
        None
    };
    let tokenizer = if is_context_v32 {
        match value.get("tokenizer") {
            Some(Value::Null) => None,
            Some(tokenizer) => Some(parse_tokenizer_checkpoint(tokenizer)?),
            None => return Err("Checkpoint BPE tokenizer field is missing.".into()),
        }
    } else {
        None
    };
    let model = SeededContextModel {
        seed,
        rank,
        context_length,
        context_buckets,
        vocabulary,
        tokenizer,
        coefficients,
        bias,
        ttt_e2e: (is_context_v10
            || is_context_v11
            || is_context_v12
            || is_context_v13
            || is_context_v14
            || is_context_v15
            || is_context_v16
            || is_context_v17
            || is_context_v24
            || is_context_v25
            || is_context_v26
            || is_context_v27
            || is_context_v28)
            && value
                .get("ttt_e2e")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        recurrent,
        media_projectors: if is_context_v18
            || is_context_v19
            || is_context_v20
            || is_context_v21
            || is_context_v22
            || is_context_v23
            || is_context_v24
            || is_context_v25
            || is_context_v26
            || is_context_v27
            || is_context_v28
        {
            match value.get("media_projectors") {
                None | Some(Value::Null) => None,
                Some(projectors) => Some(parse_media_projectors(projectors)?),
            }
        } else {
            None
        },
    };
    validate_model(&model)?;
    Ok(model)
}

fn parse_recurrent_mixer(
    value: &Value,
    require_mixer_kind: bool,
    require_layer_stack: bool,
    require_rosa: bool,
    require_adapter_order: bool,
    require_sulora: bool,
    require_rosa_tau: bool,
    require_ttt_hidden_state: bool,
    require_gated_delta_normalization: bool,
    require_rosa_recurrence: bool,
    require_sulora_stack_position: bool,
    require_learned_ttt_rate: bool,
    require_state_matrix: bool,
    require_seeded_tanh_projection: bool,
    require_jepa: bool,
    require_titans_rma: bool,
) -> Result<DifferentiableRecurrentMixer, String> {
    let dimension = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|dimension| usize::try_from(dimension).ok())
            .ok_or_else(|| format!("Checkpoint recurrent {name} is missing or invalid."))
    };
    let adapter = match value.get("adapter") {
        None | Some(Value::Null) => None,
        Some(adapter) => Some(parse_seeded_adapter(adapter)?),
    };
    let moslora_adapter = match value.get("moslora_adapter") {
        None | Some(Value::Null) => None,
        Some(adapter) => Some(parse_moslora_adapter(adapter)?),
    };
    let sulora_adapter = if require_sulora {
        match value.get("sulora_adapter") {
            None | Some(Value::Null) => None,
            Some(adapter) => Some(parse_sulora_adapter(adapter)?),
        }
    } else {
        None
    };
    let sulora_stack_position = if require_sulora_stack_position {
        match value.get("sulora_stack_position") {
            Some(Value::Null) => None,
            Some(position) => Some(
                position
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| {
                        "Checkpoint SuLoRA stack position is missing or invalid.".to_string()
                    })?,
            ),
            None => return Err("Checkpoint SuLoRA stack position is missing or invalid.".into()),
        }
    } else {
        None
    };
    let rosa_adapter = if require_rosa {
        match value.get("rosa_adapter") {
            None | Some(Value::Null) => None,
            Some(adapter) => {
                let input_gradient_tau_micros = if require_rosa_tau {
                    adapter
                        .get("input_gradient_tau_micros")
                        .and_then(Value::as_u64)
                        .and_then(|tau| u32::try_from(tau).ok())
                        .ok_or_else(|| {
                            "Checkpoint ROSA input-gradient tau is missing or invalid.".to_string()
                        })?
                } else {
                    crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS
                };
                Some(RosaInspiredAdapter {
                    embedding_zero: parse_float_array(
                        adapter.get("embedding_zero"),
                        "ROSA zero embedding",
                    )?,
                    embedding_one: parse_float_array(
                        adapter.get("embedding_one"),
                        "ROSA one embedding",
                    )?,
                    input_gradient_tau_micros,
                })
            }
        }
    } else {
        None
    };
    let adapter_order = if require_adapter_order {
        value
            .get("adapter_order")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                "Checkpoint post-stack adapter order is missing or invalid.".to_string()
            })?
            .iter()
            .map(|kind| match kind.as_str() {
                Some("seeded_legacy") => Ok(PostStackAdapterKind::SeededLegacy),
                Some("rosa") => Ok(PostStackAdapterKind::Rosa),
                Some("moslora") => Ok(PostStackAdapterKind::MosLora),
                Some("sulora") if require_sulora => Ok(PostStackAdapterKind::SuLora),
                _ => Err("Checkpoint post-stack adapter kind is unsupported.".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let enabled_count = usize::from(adapter.is_some())
            + usize::from(rosa_adapter.is_some())
            + usize::from(moslora_adapter.is_some())
            + usize::from(sulora_adapter.is_some());
        if enabled_count > 1 {
            return Err("Pre-v13 checkpoints cannot contain multiple post-stack adapters.".into());
        }
        [
            adapter.as_ref().map(|_| PostStackAdapterKind::SeededLegacy),
            rosa_adapter.as_ref().map(|_| PostStackAdapterKind::Rosa),
            moslora_adapter
                .as_ref()
                .map(|_| PostStackAdapterKind::MosLora),
            sulora_adapter
                .as_ref()
                .map(|_| PostStackAdapterKind::SuLora),
        ]
        .into_iter()
        .flatten()
        .collect()
    };
    let mixer_kind = match value.get("mixer_kind").and_then(Value::as_str) {
        Some("tanh_rnn") => RunnableMixerKind::TanhRnn,
        Some("liv_convolution") => RunnableMixerKind::LivConvolution,
        Some("gated_delta_net") => RunnableMixerKind::GatedDeltaNet,
        Some("state_matrix_v1") if require_state_matrix => RunnableMixerKind::StateMatrix,
        Some("ttt_e2e_hidden_state") => RunnableMixerKind::TttE2eHiddenState,
        Some("rosa_recurrence") => RunnableMixerKind::Rosa,
        Some("jepa_predictor") if require_jepa => RunnableMixerKind::JepaPredictor,
        Some("jepa_predictor") => {
            return Err("JEPA predictors require checkpoint schema v33 or newer.".into())
        }
        Some("titans") if require_titans_rma => RunnableMixerKind::Titans,
        Some("titans") => {
            return Err("Titans layers require checkpoint schema v34 or newer.".into())
        }
        Some("rma") if require_titans_rma => RunnableMixerKind::Rma,
        Some("rma") => return Err("RMA layers require checkpoint schema v34 or newer.".into()),
        Some(_) => return Err("Checkpoint recurrent mixer kind is unsupported.".into()),
        None if !require_mixer_kind => RunnableMixerKind::TanhRnn,
        None => return Err("Checkpoint recurrent mixer kind is missing.".into()),
    };
    let liv = match value.get("liv") {
        None | Some(Value::Null)
            if !require_mixer_kind || mixer_kind != RunnableMixerKind::LivConvolution =>
        {
            None
        }
        None | Some(Value::Null) => return Err("Checkpoint LIV mixer tensors are missing.".into()),
        Some(liv) => Some(parse_liv_mixer(liv)?),
    };
    let gated_delta = match value.get("gated_delta") {
        None | Some(Value::Null) if mixer_kind != RunnableMixerKind::GatedDeltaNet => None,
        None | Some(Value::Null) => {
            return Err("Checkpoint Gated DeltaNet projections are missing.".into())
        }
        Some(gated_delta) => Some(parse_gated_delta_mixer(
            gated_delta,
            require_gated_delta_normalization,
        )?),
    };
    let additional_layers = if require_layer_stack {
        value
            .get("additional_layers")
            .and_then(Value::as_array)
            .ok_or_else(|| "Checkpoint ordered recurrence layers are missing.".to_string())?
            .iter()
            .map(|layer| {
                parse_recurrent_layer(
                    layer,
                    require_ttt_hidden_state,
                    require_gated_delta_normalization,
                    require_rosa_recurrence,
                    require_learned_ttt_rate,
                    require_state_matrix,
                    require_seeded_tanh_projection,
                    require_jepa,
                    require_titans_rma,
                )
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let state_matrix = parse_state_matrix_component(value, mixer_kind, require_state_matrix)?;
    let ttt_hidden_state = parse_ttt_component(
        value,
        mixer_kind,
        require_ttt_hidden_state,
        require_learned_ttt_rate,
    )?;
    let rosa = parse_rosa_component(value, mixer_kind, require_rosa_recurrence)?;
    let seeded_tanh_projection =
        parse_seeded_tanh_rnn_projection(value, require_seeded_tanh_projection)?;
    let embedding_dim = dimension("embedding_dim")?;
    let hidden_dim = dimension("hidden_dim")?;
    let jepa = parse_jepa_component(value, mixer_kind, require_jepa, hidden_dim, embedding_dim)?;
    let jepa_ema = parse_jepa_ema_component(value, &jepa, require_titans_rma)?;
    let titans = parse_titans_component(value, mixer_kind, require_titans_rma, hidden_dim)?;
    let rma = parse_rma_component(value, mixer_kind, require_titans_rma, hidden_dim)?;
    Ok(DifferentiableRecurrentMixer {
        mixer_kind,
        embedding_dim,
        hidden_dim,
        embeddings: parse_float_array(value.get("embeddings"), "recurrent embeddings")?,
        input_weights: parse_float_array(value.get("input_weights"), "recurrent input weights")?,
        recurrent_weights: parse_float_array(value.get("recurrent_weights"), "recurrent weights")?,
        seeded_tanh_projection,
        hidden_bias: parse_float_array(value.get("hidden_bias"), "recurrent hidden bias")?,
        liv,
        gated_delta,
        state_matrix,
        ttt_hidden_state,
        rosa,
        jepa,
        jepa_ema,
        titans,
        rma,
        additional_layers,
        adapter,
        moslora_adapter,
        rosa_adapter,
        sulora_adapter,
        sulora_stack_position,
        adapter_order,
    })
}

fn parse_seeded_tanh_rnn_projection(
    value: &Value,
    required: bool,
) -> Result<Option<SeededTanhRnnProjection>, String> {
    let component = value.get("seeded_tanh_projection");
    if required && component.is_none() {
        return Err("Checkpoint tanh-RNN projection storage mode is missing.".into());
    }
    if !required && component.is_some_and(|component| !component.is_null()) {
        return Err("Seeded tanh-RNN projections require checkpoint schema v31 or newer.".into());
    }
    match component {
        None | Some(Value::Null) => Ok(None),
        Some(component) => {
            let generator_version = component
                .get("generator_version")
                .and_then(Value::as_u64)
                .and_then(|value| u8::try_from(value).ok())
                .ok_or_else(|| {
                    "Checkpoint tanh-RNN projection generator version is missing or invalid."
                        .to_string()
                })?;
            let seed = component
                .get("seed")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    "Checkpoint tanh-RNN projection seed is missing or invalid.".to_string()
                })?;
            let residual_rank = component
                .get("residual_rank")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    "Checkpoint tanh-RNN residual rank is missing or invalid.".to_string()
                })?;
            Ok(Some(SeededTanhRnnProjection {
                generator_version,
                seed,
                residual_rank,
                input_left: parse_float_array(
                    component.get("input_left"),
                    "tanh-RNN input residual left factor",
                )?,
                input_right: parse_float_array(
                    component.get("input_right"),
                    "tanh-RNN input residual right factor",
                )?,
                recurrent_left: parse_float_array(
                    component.get("recurrent_left"),
                    "tanh-RNN recurrent residual left factor",
                )?,
                recurrent_right: parse_float_array(
                    component.get("recurrent_right"),
                    "tanh-RNN recurrent residual right factor",
                )?,
            }))
        }
    }
}

fn parse_ttt_component(
    value: &Value,
    mixer_kind: RunnableMixerKind,
    required: bool,
    require_learned_rate: bool,
) -> Result<Option<TttHiddenStateMixer>, String> {
    let component = value.get("ttt_hidden_state");
    match (mixer_kind, component) {
        (_, None | Some(Value::Null)) if mixer_kind != RunnableMixerKind::TttE2eHiddenState => {
            Ok(None)
        }
        (RunnableMixerKind::TttE2eHiddenState, None | Some(Value::Null)) if !required => Ok(None),
        (RunnableMixerKind::TttE2eHiddenState, None | Some(Value::Null)) => {
            Err("Checkpoint TTT-E2E Hidden State tensors are missing.".into())
        }
        (_, Some(Value::Null)) => Ok(None),
        (kind, Some(_)) if kind != RunnableMixerKind::TttE2eHiddenState => Err(
            "Checkpoint contains TTT-E2E Hidden State tensors for a different mixer kind.".into(),
        ),
        (RunnableMixerKind::TttE2eHiddenState, Some(component)) => {
            let dimension = |name: &str| {
                component
                    .get(name)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| {
                        format!("Checkpoint TTT-E2E Hidden State {name} is missing or invalid.")
                    })
            };
            let rate = component
                .get("inner_learning_rate_micros")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    "Checkpoint TTT-E2E Hidden State update rate is missing or invalid.".to_string()
                })?;
            let learned_rate = match component.get("learned_inner_learning_rate") {
                Some(value) if require_learned_rate => value
                    .as_f64()
                    .map(|value| value as f32)
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        "Checkpoint TTT-E2E Hidden State learned rate is missing or invalid."
                            .to_string()
                    })?,
                _ if !require_learned_rate => rate as f32 / 1_000_000.0,
                _ => {
                    return Err(
                        "Checkpoint TTT-E2E Hidden State learned rate is missing or invalid."
                            .into(),
                    )
                }
            };
            if require_learned_rate
                && !(crate::architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
                    ..=crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0)
                    .contains(&learned_rate)
            {
                return Err("Checkpoint TTT-E2E Hidden State learned rate is out of range.".into());
            }
            let mixer = TttHiddenStateMixer {
                input_dim: dimension("input_dim")?,
                hidden_dim: dimension("hidden_dim")?,
                config: TttHiddenStateConfig {
                    inner_learning_rate_micros: rate,
                },
                inner_learning_rate: learned_rate,
                qkv_projection: parse_float_array(
                    component.get("qkv_projection"),
                    "TTT-E2E QKV projection",
                )?,
                qkv_bias: parse_float_array(component.get("qkv_bias"), "TTT-E2E QKV bias")?,
                decay_projection: parse_float_array(
                    component.get("decay_projection"),
                    "TTT-E2E decay projection",
                )?,
                decay_bias: parse_float_array(component.get("decay_bias"), "TTT-E2E decay bias")?,
                update_projection: parse_float_array(
                    component.get("update_projection"),
                    "TTT-E2E update projection",
                )?,
                update_bias: component
                    .get("update_bias")
                    .and_then(Value::as_f64)
                    .map(|value| value as f32)
                    .ok_or_else(|| {
                        "Checkpoint TTT-E2E update bias is missing or invalid.".to_string()
                    })?,
                initial_state: parse_float_array(
                    component.get("initial_state"),
                    "TTT-E2E initial state",
                )?,
            };
            mixer.validate()?;
            Ok(Some(mixer))
        }
        _ => Err("Checkpoint TTT-E2E Hidden State mixer configuration is inconsistent.".into()),
    }
}

fn parse_jepa_component(
    value: &Value,
    mixer_kind: RunnableMixerKind,
    required: bool,
    expected_state_dim: usize,
    expected_input_dim: usize,
) -> Result<Option<StatePredictor>, String> {
    let component = value.get("jepa_predictor");
    if required && component.is_none() {
        return Err("Checkpoint JEPA predictor field is missing.".into());
    }
    if !required && component.is_some_and(|component| !component.is_null()) {
        return Err("JEPA predictors require checkpoint schema v33 or newer.".into());
    }
    match (mixer_kind, component) {
        (RunnableMixerKind::JepaPredictor, Some(component)) if !component.is_null() => {
            let dimension = |name: &str| {
                component
                    .get(name)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| format!("Checkpoint JEPA {name} is missing or invalid."))
            };
            let residual = component
                .get("residual")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    "Checkpoint JEPA residual flag is missing or invalid.".to_string()
                })?;
            let predictor = StatePredictor {
                state_dim: dimension("state_dim")?,
                input_dim: dimension("input_dim")?,
                hid: dimension("hid")?,
                residual,
                w1: parse_float_array(component.get("w1"), "JEPA first projection")?,
                b1: parse_float_array(component.get("b1"), "JEPA first bias")?,
                w2: parse_float_array(component.get("w2"), "JEPA output projection")?,
                b2: parse_float_array(component.get("b2"), "JEPA output bias")?,
            };
            if predictor.state_dim != expected_state_dim
                || predictor.input_dim != expected_input_dim
            {
                return Err("Checkpoint JEPA dimensions do not match the recurrence layer.".into());
            }
            Ok(Some(predictor))
        }
        (RunnableMixerKind::JepaPredictor, _) => {
            Err("Checkpoint JEPA predictor tensors are missing or malformed.".into())
        }
        (_, None | Some(Value::Null)) => Ok(None),
        (_, Some(_)) => Err("Checkpoint contains JEPA tensors for a different mixer kind.".into()),
    }
}

fn parse_state_bytes(component: &Value, name: &str) -> Result<Vec<u8>, String> {
    component
        .get("state")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Checkpoint {name} state bytes are missing or invalid."))?
        .iter()
        .map(|byte| {
            byte.as_u64()
                .and_then(|value| u8::try_from(value).ok())
                .ok_or_else(|| format!("Checkpoint {name} state bytes are invalid."))
        })
        .collect()
}

/// JEPA EMA target copy. Schema v34 stores it explicitly; older checkpoints
/// (or a missing/null field) restart the EMA from the online predictor.
fn parse_jepa_ema_component(
    value: &Value,
    jepa: &Option<StatePredictor>,
    required: bool,
) -> Result<Option<StatePredictor>, String> {
    let component = value.get("jepa_ema_predictor");
    if required && component.is_none() {
        return Err("Checkpoint JEPA EMA predictor field is missing.".into());
    }
    if !required && component.is_some_and(|component| !component.is_null()) {
        return Err("JEPA EMA predictors require checkpoint schema v34 or newer.".into());
    }
    match (jepa, component) {
        (Some(predictor), Some(component)) if !component.is_null() => {
            let dimension = |name: &str| {
                component
                    .get(name)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| format!("Checkpoint JEPA EMA {name} is missing or invalid."))
            };
            let ema = StatePredictor {
                state_dim: dimension("state_dim")?,
                input_dim: dimension("input_dim")?,
                hid: dimension("hid")?,
                residual: component
                    .get("residual")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| {
                        "Checkpoint JEPA EMA residual flag is missing or invalid.".to_string()
                    })?,
                w1: parse_float_array(component.get("w1"), "JEPA EMA first projection")?,
                b1: parse_float_array(component.get("b1"), "JEPA EMA first bias")?,
                w2: parse_float_array(component.get("w2"), "JEPA EMA output projection")?,
                b2: parse_float_array(component.get("b2"), "JEPA EMA output bias")?,
            };
            if ema.state_dim != predictor.state_dim
                || ema.input_dim != predictor.input_dim
                || ema.hid != predictor.hid
                || ema.residual != predictor.residual
                || ema.w1.len() != predictor.w1.len()
                || ema.b1.len() != predictor.b1.len()
                || ema.w2.len() != predictor.w2.len()
                || ema.b2.len() != predictor.b2.len()
            {
                return Err(
                    "Checkpoint JEPA EMA dimensions do not match the online predictor.".into(),
                );
            }
            Ok(Some(ema))
        }
        (Some(predictor), _) => Ok(Some(predictor.clone())),
        (None, None | Some(Value::Null)) => Ok(None),
        (None, Some(_)) => {
            Err("Checkpoint contains JEPA EMA tensors without an online JEPA predictor.".into())
        }
    }
}

fn parse_titans_component(
    value: &Value,
    mixer_kind: RunnableMixerKind,
    required: bool,
    expected_dim: usize,
) -> Result<Option<TitansMemory>, String> {
    let component = value.get("titans");
    if required && component.is_none() {
        return Err("Checkpoint Titans field is missing.".into());
    }
    if !required && component.is_some_and(|component| !component.is_null()) {
        return Err("Titans layers require checkpoint schema v34 or newer.".into());
    }
    match (mixer_kind, component) {
        (RunnableMixerKind::Titans, Some(component)) if !component.is_null() => {
            let memory = TitansMemory::from_bytes(&parse_state_bytes(component, "Titans")?)
                .map_err(|error| format!("Checkpoint Titans state is invalid: {error}"))?;
            let config = memory.config();
            let dimension = |name: &str| {
                component
                    .get(name)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
            };
            let params = parse_float_array(component.get("params"), "Titans parameters")?;
            if config.dim != expected_dim
                || dimension("dim") != Some(config.dim)
                || dimension("mem_hidden") != Some(config.mem_hidden)
                || dimension("rank") != Some(config.rank)
                || dimension("persistent_tokens") != Some(config.persistent_tokens)
                || component.get("mode").and_then(Value::as_str) != Some(config.mode.label())
                || component.get("write_enabled").and_then(Value::as_bool)
                    != Some(config.write_enabled)
                || params != memory.params_flat()
            {
                return Err(
                    "Checkpoint Titans config/params do not match the stored state.".into(),
                );
            }
            Ok(Some(memory))
        }
        (RunnableMixerKind::Titans, _) => {
            Err("Checkpoint Titans tensors are missing or malformed.".into())
        }
        (_, None | Some(Value::Null)) => Ok(None),
        (_, Some(_)) => {
            Err("Checkpoint contains Titans tensors for a different mixer kind.".into())
        }
    }
}

fn parse_rma_component(
    value: &Value,
    mixer_kind: RunnableMixerKind,
    required: bool,
    expected_dim: usize,
) -> Result<Option<RmaMixer>, String> {
    let component = value.get("rma");
    if required && component.is_none() {
        return Err("Checkpoint RMA field is missing.".into());
    }
    if !required && component.is_some_and(|component| !component.is_null()) {
        return Err("RMA layers require checkpoint schema v34 or newer.".into());
    }
    match (mixer_kind, component) {
        (RunnableMixerKind::Rma, Some(component)) if !component.is_null() => {
            let memory = RmaMixer::from_bytes(&parse_state_bytes(component, "RMA")?)
                .map_err(|error| format!("Checkpoint RMA state is invalid: {error}"))?;
            let config = memory.config();
            let dimension = |name: &str| {
                component
                    .get(name)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
            };
            let params = parse_float_array(component.get("params"), "RMA parameters")?;
            if config.dim != expected_dim
                || dimension("dim") != Some(config.dim)
                || dimension("slots") != Some(config.slots)
                || component.get("write_enabled").and_then(Value::as_bool)
                    != Some(config.write_enabled)
                || params != memory.params_flat()
            {
                return Err("Checkpoint RMA config/params do not match the stored state.".into());
            }
            Ok(Some(memory))
        }
        (RunnableMixerKind::Rma, _) => {
            Err("Checkpoint RMA tensors are missing or malformed.".into())
        }
        (_, None | Some(Value::Null)) => Ok(None),
        (_, Some(_)) => Err("Checkpoint contains RMA tensors for a different mixer kind.".into()),
    }
}

fn parse_rosa_component(
    value: &Value,
    mixer_kind: RunnableMixerKind,
    required: bool,
) -> Result<Option<RosaInspiredAdapter>, String> {
    let component = value.get("rosa_recurrence");
    match (mixer_kind, component) {
        (RunnableMixerKind::Rosa, None | Some(Value::Null)) if !required => Ok(None),
        (RunnableMixerKind::Rosa, None | Some(Value::Null)) => {
            Err("Checkpoint ROSA recurrence tensors are missing.".into())
        }
        (RunnableMixerKind::Rosa, Some(component)) => {
            let input_gradient_tau_micros = component
                .get("input_gradient_tau_micros")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    "Checkpoint ROSA recurrence input-gradient tau is missing or invalid."
                        .to_string()
                })?;
            let rosa = RosaInspiredAdapter {
                embedding_zero: parse_float_array(
                    component.get("embedding_zero"),
                    "ROSA recurrence zero embedding",
                )?,
                embedding_one: parse_float_array(
                    component.get("embedding_one"),
                    "ROSA recurrence one embedding",
                )?,
                input_gradient_tau_micros,
            };
            if !(crate::rosa::MIN_ROSA_INPUT_GRADIENT_TAU_MICROS
                ..=crate::rosa::MAX_ROSA_INPUT_GRADIENT_TAU_MICROS)
                .contains(&rosa.input_gradient_tau_micros)
            {
                return Err(
                    "Checkpoint ROSA recurrence input-gradient tau is out of range.".into(),
                );
            }
            Ok(Some(rosa))
        }
        (_, None | Some(Value::Null)) => Ok(None),
        (_, Some(_)) => {
            Err("Checkpoint contains ROSA recurrence tensors for a different mixer kind.".into())
        }
    }
}

fn parse_recurrent_layer(
    value: &Value,
    require_ttt_hidden_state: bool,
    require_gated_delta_normalization: bool,
    require_rosa_recurrence: bool,
    require_learned_ttt_rate: bool,
    require_state_matrix: bool,
    require_seeded_tanh_projection: bool,
    require_jepa: bool,
    require_titans_rma: bool,
) -> Result<RecurrentMixerLayer, String> {
    let dimension = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|dimension| usize::try_from(dimension).ok())
            .ok_or_else(|| format!("Checkpoint recurrence layer {name} is missing or invalid."))
    };
    let mixer_kind = match value.get("mixer_kind").and_then(Value::as_str) {
        Some("tanh_rnn") => RunnableMixerKind::TanhRnn,
        Some("liv_convolution") => RunnableMixerKind::LivConvolution,
        Some("gated_delta_net") => RunnableMixerKind::GatedDeltaNet,
        Some("state_matrix_v1") if require_state_matrix => RunnableMixerKind::StateMatrix,
        Some("ttt_e2e_hidden_state") => RunnableMixerKind::TttE2eHiddenState,
        Some("rosa_recurrence") => RunnableMixerKind::Rosa,
        Some("jepa_predictor") if require_jepa => RunnableMixerKind::JepaPredictor,
        Some("jepa_predictor") => {
            return Err("JEPA predictors require checkpoint schema v33 or newer.".into())
        }
        Some("titans") if require_titans_rma => RunnableMixerKind::Titans,
        Some("titans") => {
            return Err("Titans layers require checkpoint schema v34 or newer.".into())
        }
        Some("rma") if require_titans_rma => RunnableMixerKind::Rma,
        Some("rma") => return Err("RMA layers require checkpoint schema v34 or newer.".into()),
        _ => return Err("Checkpoint recurrence layer kind is unsupported.".into()),
    };
    let liv = match value.get("liv") {
        None | Some(Value::Null) if mixer_kind != RunnableMixerKind::LivConvolution => None,
        Some(liv) if !liv.is_null() => Some(parse_liv_mixer(liv)?),
        None | Some(Value::Null) => {
            return Err("Checkpoint recurrence layer LIV tensors are missing.".into())
        }
        Some(_) => return Err("Checkpoint recurrence layer LIV tensors are malformed.".into()),
    };
    let gated_delta = match value.get("gated_delta") {
        None | Some(Value::Null) if mixer_kind != RunnableMixerKind::GatedDeltaNet => None,
        Some(gated_delta) if !gated_delta.is_null() => Some(parse_gated_delta_mixer(
            gated_delta,
            require_gated_delta_normalization,
        )?),
        None | Some(Value::Null) => {
            return Err("Checkpoint recurrence layer Gated DeltaNet tensors are missing.".into())
        }
        Some(_) => {
            return Err("Checkpoint recurrence layer Gated DeltaNet tensors are malformed.".into())
        }
    };
    let state_matrix = parse_state_matrix_component(value, mixer_kind, require_state_matrix)?;
    let ttt_hidden_state = parse_ttt_component(
        value,
        mixer_kind,
        require_ttt_hidden_state,
        require_learned_ttt_rate,
    )?;
    let rosa = parse_rosa_component(value, mixer_kind, require_rosa_recurrence)?;
    let seeded_tanh_projection =
        parse_seeded_tanh_rnn_projection(value, require_seeded_tanh_projection)?;
    let input_dim = dimension("input_dim")?;
    let hidden_dim = dimension("hidden_dim")?;
    let jepa = parse_jepa_component(value, mixer_kind, require_jepa, hidden_dim, input_dim)?;
    let jepa_ema = parse_jepa_ema_component(value, &jepa, require_titans_rma)?;
    let titans = parse_titans_component(value, mixer_kind, require_titans_rma, hidden_dim)?;
    let rma = parse_rma_component(value, mixer_kind, require_titans_rma, hidden_dim)?;
    Ok(RecurrentMixerLayer {
        mixer_kind,
        input_dim,
        hidden_dim,
        input_weights: parse_float_array(value.get("input_weights"), "layer input weights")?,
        recurrent_weights: parse_float_array(
            value.get("recurrent_weights"),
            "layer recurrent weights",
        )?,
        seeded_tanh_projection,
        hidden_bias: parse_float_array(value.get("hidden_bias"), "layer hidden bias")?,
        liv,
        gated_delta,
        state_matrix,
        ttt_hidden_state,
        rosa,
        jepa,
        jepa_ema,
        titans,
        rma,
    })
}

fn parse_liv_mixer(value: &Value) -> Result<LivConvolutionMixer, String> {
    Ok(LivConvolutionMixer {
        input_projection: parse_float_array(value.get("input_projection"), "LIV input projection")?,
        convolution_width: value
            .get("convolution_width")
            .and_then(Value::as_u64)
            .and_then(|width| usize::try_from(width).ok())
            .unwrap_or(DEFAULT_LIV_CONVOLUTION_WIDTH),
        convolution_weights: parse_float_array(
            value.get("convolution_weights"),
            "LIV convolution weights",
        )?,
        output_projection: parse_float_array(
            value.get("output_projection"),
            "LIV output projection",
        )?,
    })
}

fn parse_gated_delta_mixer(
    value: &Value,
    require_qk_l2_normalization: bool,
) -> Result<GatedDeltaMixer, String> {
    let dimension = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|dimension| usize::try_from(dimension).ok())
            .ok_or_else(|| format!("Checkpoint Gated DeltaNet {name} is missing or invalid."))
    };
    let scalar = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_f64)
            .map(|number| number as f32)
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("Checkpoint Gated DeltaNet {name} is missing or invalid."))
    };
    let qk_l2_normalization = match value.get("qk_l2_normalization") {
        Some(Value::Bool(enabled)) => *enabled,
        None if !require_qk_l2_normalization => false,
        _ => {
            return Err(
                "Checkpoint Gated DeltaNet q/k normalization flag is missing or invalid.".into(),
            )
        }
    };
    Ok(GatedDeltaMixer {
        embedding_dim: dimension("embedding_dim")?,
        hidden_dim: dimension("hidden_dim")?,
        qk_l2_normalization,
        qkv_projection: parse_float_array(
            value.get("qkv_projection"),
            "Gated DeltaNet q/k/v projection",
        )?,
        qkv_bias: parse_float_array(value.get("qkv_bias"), "Gated DeltaNet q/k/v bias")?,
        alpha_projection: parse_float_array(
            value.get("alpha_projection"),
            "Gated DeltaNet alpha projection",
        )?,
        alpha_bias: scalar("alpha_bias")?,
        beta_projection: parse_float_array(
            value.get("beta_projection"),
            "Gated DeltaNet beta projection",
        )?,
        beta_bias: scalar("beta_bias")?,
    })
}

fn parse_state_matrix_component(
    value: &Value,
    mixer_kind: RunnableMixerKind,
    required: bool,
) -> Result<Option<StateMatrixMixer>, String> {
    let component = value.get("state_matrix");
    match (mixer_kind, component) {
        (RunnableMixerKind::StateMatrix, None | Some(Value::Null)) if !required => Ok(None),
        (RunnableMixerKind::StateMatrix, None | Some(Value::Null)) => {
            Err("Checkpoint State Matrix tensors are missing.".into())
        }
        (RunnableMixerKind::StateMatrix, Some(component)) => {
            let dimension = |name: &str| {
                component
                    .get(name)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| format!("Checkpoint State Matrix {name} is missing or invalid."))
            };
            let write_bias = component
                .get("write_bias")
                .and_then(Value::as_f64)
                .map(|value| value as f32)
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    "Checkpoint State Matrix write bias is missing or invalid.".to_string()
                })?;
            let mixer = StateMatrixMixer {
                input_dim: dimension("input_dim")?,
                hidden_dim: dimension("hidden_dim")?,
                state_dim: dimension("state_dim")?,
                key_projection: parse_float_array(
                    component.get("key_projection"),
                    "State Matrix key projection",
                )?,
                key_bias: parse_float_array(component.get("key_bias"), "State Matrix key bias")?,
                value_projection: parse_float_array(
                    component.get("value_projection"),
                    "State Matrix value projection",
                )?,
                value_bias: parse_float_array(
                    component.get("value_bias"),
                    "State Matrix value bias",
                )?,
                query_projection: parse_float_array(
                    component.get("query_projection"),
                    "State Matrix query projection",
                )?,
                query_bias: parse_float_array(
                    component.get("query_bias"),
                    "State Matrix query bias",
                )?,
                row_retention_projection: parse_float_array(
                    component.get("row_retention_projection"),
                    "State Matrix row-retention projection",
                )?,
                row_retention_bias: parse_float_array(
                    component.get("row_retention_bias"),
                    "State Matrix row-retention bias",
                )?,
                column_retention_projection: parse_float_array(
                    component.get("column_retention_projection"),
                    "State Matrix column-retention projection",
                )?,
                column_retention_bias: parse_float_array(
                    component.get("column_retention_bias"),
                    "State Matrix column-retention bias",
                )?,
                write_projection: parse_float_array(
                    component.get("write_projection"),
                    "State Matrix write projection",
                )?,
                write_bias,
                initial_state: parse_float_array(
                    component.get("initial_state"),
                    "State Matrix initial state",
                )?,
                readout_projection: parse_float_array(
                    component.get("readout_projection"),
                    "State Matrix readout projection",
                )?,
                skip_projection: parse_float_array(
                    component.get("skip_projection"),
                    "State Matrix skip projection",
                )?,
                output_bias: parse_float_array(
                    component.get("output_bias"),
                    "State Matrix output bias",
                )?,
            };
            mixer.validate()?;
            Ok(Some(mixer))
        }
        (_, None | Some(Value::Null)) => Ok(None),
        (_, Some(_)) => {
            Err("Checkpoint contains State Matrix tensors for a different mixer kind.".into())
        }
    }
}

fn parse_seeded_adapter(value: &Value) -> Result<SeededLowRankAdapter, String> {
    let dimension = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|dimension| usize::try_from(dimension).ok())
            .ok_or_else(|| format!("Checkpoint adapter {name} is missing or invalid."))
    };
    let initialization_seed = value
        .get("initialization_seed")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            "Checkpoint adapter initialization seed is missing or invalid.".to_string()
        })?;
    Ok(SeededLowRankAdapter {
        rank: dimension("rank")?,
        seed_count: dimension("seed_count")?,
        input_width: dimension("input_width")?,
        output_width: dimension("output_width")?,
        initialization_seed,
        input_factors: parse_float_array(value.get("input_factors"), "adapter input factors")?,
        output_factors: parse_float_array(value.get("output_factors"), "adapter output factors")?,
    })
}

fn parse_moslora_adapter(value: &Value) -> Result<MosLoraAdapter, String> {
    let dimension = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|dimension| usize::try_from(dimension).ok())
            .ok_or_else(|| format!("Checkpoint MoSLoRA {name} is missing or invalid."))
    };
    let initialization_seed = value
        .get("initialization_seed")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            "Checkpoint MoSLoRA initialization seed is missing or invalid.".to_string()
        })?;
    Ok(MosLoraAdapter {
        rank: dimension("rank")?,
        alpha: dimension("alpha")?,
        input_width: dimension("input_width")?,
        output_width: dimension("output_width")?,
        initialization_seed,
        input_factors: parse_float_array(value.get("input_factors"), "MoSLoRA A factors")?,
        mixer: parse_float_array(value.get("mixer"), "MoSLoRA W mixer")?,
        output_factors: parse_float_array(value.get("output_factors"), "MoSLoRA B factors")?,
    })
}

fn parse_sulora_adapter(value: &Value) -> Result<SuLoraAdapter, String> {
    let dimension = |name: &str| {
        value
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|dimension| usize::try_from(dimension).ok())
            .ok_or_else(|| format!("Checkpoint SuLoRA {name} is missing or invalid."))
    };
    let initialization_seed = value
        .get("initialization_seed")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            "Checkpoint SuLoRA initialization seed is missing or invalid.".to_string()
        })?;
    Ok(SuLoraAdapter {
        rank: dimension("rank")?,
        expert_count: dimension("expert_count")?,
        alpha: dimension("alpha")?,
        input_width: dimension("input_width")?,
        output_width: dimension("output_width")?,
        initialization_seed,
        input_basis: parse_float_array(value.get("input_basis"), "SuLoRA frozen input basis")?,
        subspaces: parse_float_array(value.get("subspaces"), "SuLoRA output subspaces")?,
        router: parse_float_array(value.get("router"), "SuLoRA router")?,
    })
}

fn parse_float_array(value: Option<&Value>, field: &str) -> Result<Vec<f32>, String> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Checkpoint {field} are missing."))?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map(|number| number as f32)
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("Checkpoint {field} contain an invalid number."))
        })
        .collect()
}

fn parse_media_projectors(value: &Value) -> Result<TrainableMediaProjectors, String> {
    let embedding_dim = value
        .get("embedding_dim")
        .and_then(Value::as_u64)
        .and_then(|dimension| usize::try_from(dimension).ok())
        .filter(|dimension| (1..=MAX_RUNNABLE_EMBEDDING_DIM).contains(dimension))
        .ok_or_else(|| "Checkpoint media projector width is missing or invalid.".to_string())?;
    let projectors = TrainableMediaProjectors {
        embedding_dim,
        image: parse_float_array(value.get("image"), "image projector")?,
        audio: parse_float_array(value.get("audio"), "audio projector")?,
        video: parse_float_array(value.get("video"), "video projector")?,
    };
    projectors.validate(embedding_dim)?;
    Ok(projectors)
}

#[allow(clippy::too_many_arguments)] // Each optional mixer tensor family is independently validated.
fn recurrent_layer_shapes_valid(
    kind: RunnableMixerKind,
    input_dim: usize,
    hidden_dim: usize,
    input_weights: &[f32],
    recurrent_weights: &[f32],
    seeded_tanh_projection: Option<&SeededTanhRnnProjection>,
    hidden_bias: &[f32],
    liv: Option<&LivConvolutionMixer>,
    gated_delta: Option<&GatedDeltaMixer>,
    state_matrix: Option<&StateMatrixMixer>,
    ttt_hidden_state: Option<&TttHiddenStateMixer>,
    rosa: Option<&RosaInspiredAdapter>,
    jepa: Option<&StatePredictor>,
    jepa_ema: Option<&StatePredictor>,
    titans: Option<&TitansMemory>,
    rma: Option<&RmaMixer>,
) -> bool {
    let jepa_valid = match jepa {
        Some(predictor) if kind == RunnableMixerKind::JepaPredictor => {
            predictor.state_dim == hidden_dim
                && predictor.input_dim == input_dim
                && (1..=MAX_RUNNABLE_HIDDEN_DIM * 2).contains(&predictor.hid)
                && (1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&input_dim)
                && (1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&hidden_dim)
                && !predictor.residual
                && predictor.w1.len() == predictor.hid * (hidden_dim + input_dim)
                && predictor.b1.len() == predictor.hid
                && predictor.w2.len() == hidden_dim * predictor.hid
                && predictor.b2.len() == hidden_dim
        }
        None if kind != RunnableMixerKind::JepaPredictor => true,
        _ => false,
    };
    if !jepa_valid {
        return false;
    }
    let jepa_ema_valid = match (jepa, jepa_ema) {
        (Some(predictor), Some(ema)) => {
            ema.state_dim == predictor.state_dim
                && ema.input_dim == predictor.input_dim
                && ema.hid == predictor.hid
                && ema.residual == predictor.residual
                && ema.w1.len() == predictor.w1.len()
                && ema.b1.len() == predictor.b1.len()
                && ema.w2.len() == predictor.w2.len()
                && ema.b2.len() == predictor.b2.len()
        }
        (None, None) => true,
        // A JEPA layer without an EMA copy is repaired at training time by
        // cloning the online predictor; an EMA without JEPA is invalid.
        (Some(_), None) => true,
        (None, Some(_)) => false,
    };
    if !jepa_ema_valid {
        return false;
    }
    let titans_valid = match titans {
        Some(memory) if kind == RunnableMixerKind::Titans => {
            input_dim == hidden_dim
                && memory.config().dim == hidden_dim
                && memory.config().validate().is_ok()
        }
        None if kind != RunnableMixerKind::Titans => true,
        _ => false,
    };
    let rma_valid = match rma {
        Some(memory) if kind == RunnableMixerKind::Rma => {
            input_dim == hidden_dim
                && memory.config().dim == hidden_dim
                && memory.config().validate().is_ok()
        }
        None if kind != RunnableMixerKind::Rma => true,
        _ => false,
    };
    if !titans_valid || !rma_valid {
        return false;
    }
    if !(1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&input_dim)
        || !(1..=MAX_RUNNABLE_HIDDEN_DIM).contains(&hidden_dim)
    {
        return false;
    }
    match kind {
        RunnableMixerKind::TanhRnn => {
            liv.is_none()
                && gated_delta.is_none()
                && state_matrix.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_none()
                && match seeded_tanh_projection {
                    Some(projection) => {
                        input_weights.is_empty()
                            && recurrent_weights.is_empty()
                            && projection.validate(input_dim, hidden_dim)
                    }
                    None => {
                        input_weights.len() == hidden_dim * input_dim
                            && recurrent_weights.len() == hidden_dim * hidden_dim
                    }
                }
                && hidden_bias.len() == hidden_dim
        }
        RunnableMixerKind::LivConvolution => {
            input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && gated_delta.is_none()
                && state_matrix.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_none()
                && liv.is_some_and(|layer| {
                    layer.input_projection.len() == 3 * hidden_dim * input_dim
                        && (MIN_LIV_CONVOLUTION_WIDTH..=MAX_LIV_CONVOLUTION_WIDTH)
                            .contains(&layer.convolution_width)
                        && layer.convolution_weights.len() == hidden_dim * layer.convolution_width
                        && layer.output_projection.len() == hidden_dim * hidden_dim
                })
        }
        RunnableMixerKind::GatedDeltaNet => {
            input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && liv.is_none()
                && state_matrix.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_none()
                && gated_delta.is_some_and(|layer| {
                    layer.embedding_dim == input_dim
                        && layer.hidden_dim == hidden_dim
                        && layer.validate().is_ok()
                })
        }
        RunnableMixerKind::TttE2eHiddenState => {
            input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && liv.is_none()
                && gated_delta.is_none()
                && state_matrix.is_none()
                && rosa.is_none()
                && ttt_hidden_state.is_some_and(|layer| {
                    layer.input_dim == input_dim
                        && layer.hidden_dim == hidden_dim
                        && layer.validate().is_ok()
                })
        }
        RunnableMixerKind::StateMatrix => {
            input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && liv.is_none()
                && gated_delta.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_none()
                && state_matrix.is_some_and(|layer| {
                    layer.input_dim == input_dim
                        && layer.hidden_dim == hidden_dim
                        && layer.validate().is_ok()
                })
        }
        RunnableMixerKind::Rosa => {
            input_dim == hidden_dim
                && input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && liv.is_none()
                && gated_delta.is_none()
                && state_matrix.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_some_and(|layer| layer.validate(hidden_dim).is_ok())
        }
        RunnableMixerKind::JepaPredictor => {
            input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && liv.is_none()
                && gated_delta.is_none()
                && state_matrix.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_none()
        }
        RunnableMixerKind::Titans | RunnableMixerKind::Rma => {
            input_dim == hidden_dim
                && input_weights.is_empty()
                && recurrent_weights.is_empty()
                && seeded_tanh_projection.is_none()
                && hidden_bias.is_empty()
                && liv.is_none()
                && gated_delta.is_none()
                && state_matrix.is_none()
                && ttt_hidden_state.is_none()
                && rosa.is_none()
        }
    }
}

fn validate_model(model: &SeededContextModel) -> Result<(), String> {
    let vocabulary_size = model.vocabulary.len();
    let (vocabulary_limit, context_limit, vocabulary_shape_valid) =
        if let Some(tokenizer) = &model.tokenizer {
            (
                MAX_TOKEN_VOCABULARY_SIZE,
                MAX_TOKEN_CONTEXT_LENGTH,
                model.vocabulary.as_slice() == tokenizer.vocabulary(),
            )
        } else {
            (
                MAX_VOCAB,
                MAX_CONTEXT_LENGTH,
                model
                    .vocabulary
                    .iter()
                    .skip(1)
                    .all(|token| token.chars().count() == 1),
            )
        };
    if !(2..=vocabulary_limit).contains(&vocabulary_size)
        || model.vocabulary.first().map(String::as_str) != Some("<unk>")
        || !(1..=MAX_RUNNABLE_READOUT_RANK).contains(&model.rank)
        || !(1..=context_limit).contains(&model.context_length)
        || !(1..=CONTEXT_BUCKET_COUNT).contains(&model.context_buckets)
        || model.coefficients.len() != model.context_buckets * model.rank
        || model.bias.len() != vocabulary_size
        || (model.ttt_e2e && model.recurrent.is_none())
        || (model.tokenizer.is_some() && model.recurrent.is_none())
        || !vocabulary_shape_valid
        || model
            .coefficients
            .iter()
            .chain(&model.bias)
            .any(|value| !value.is_finite())
    {
        return Err("Checkpoint model shape or values failed validation.".to_string());
    }
    if model.recurrent.is_none() && model.media_projectors.is_some() {
        return Err("Checkpoint media projectors require recurrent parameters.".into());
    }
    if let Some(mixer) = &model.recurrent {
        if let Some(projectors) = &model.media_projectors {
            projectors.validate(mixer.embedding_dim)?;
        }
        let recurrent_parameters = mixer.embeddings.len()
            + mixer.input_weights.len()
            + mixer.recurrent_weights.len()
            + mixer
                .seeded_tanh_projection
                .as_ref()
                .map_or(0, SeededTanhRnnProjection::parameter_count)
            + mixer.hidden_bias.len()
            + mixer
                .liv
                .as_ref()
                .map_or(0, LivConvolutionMixer::parameter_count)
            + mixer
                .gated_delta
                .as_ref()
                .map_or(0, GatedDeltaMixer::parameter_count)
            + mixer
                .state_matrix
                .as_ref()
                .map_or(0, StateMatrixMixer::parameter_count)
            + mixer
                .ttt_hidden_state
                .as_ref()
                .map_or(0, TttHiddenStateMixer::parameter_count)
            + mixer
                .rosa
                .as_ref()
                .map_or(0, RosaInspiredAdapter::parameter_count)
            + mixer.jepa.as_ref().map_or(0, StatePredictor::params)
            + mixer
                .titans
                .as_ref()
                .map_or(0, TitansMemory::parameter_count)
            + mixer.rma.as_ref().map_or(0, RmaMixer::parameter_count)
            + mixer
                .additional_layers
                .iter()
                .map(RecurrentMixerLayer::parameter_count)
                .sum::<usize>()
            + mixer
                .adapter
                .as_ref()
                .map_or(0, SeededLowRankAdapter::parameter_count)
            + mixer
                .moslora_adapter
                .as_ref()
                .map_or(0, MosLoraAdapter::parameter_count)
            + mixer
                .rosa_adapter
                .as_ref()
                .map_or(0, RosaInspiredAdapter::parameter_count)
            + mixer
                .sulora_adapter
                .as_ref()
                .map_or(0, SuLoraAdapter::trainable_parameter_count);
        let first_layer_valid = recurrent_layer_shapes_valid(
            mixer.mixer_kind,
            mixer.embedding_dim,
            mixer.hidden_dim,
            &mixer.input_weights,
            &mixer.recurrent_weights,
            mixer.seeded_tanh_projection.as_ref(),
            &mixer.hidden_bias,
            mixer.liv.as_ref(),
            mixer.gated_delta.as_ref(),
            mixer.state_matrix.as_ref(),
            mixer.ttt_hidden_state.as_ref(),
            mixer.rosa.as_ref(),
            mixer.jepa.as_ref(),
            mixer.jepa_ema.as_ref(),
            mixer.titans.as_ref(),
            mixer.rma.as_ref(),
        );
        let additional_layers_valid = mixer.additional_layers.len()
            < crate::architecture::MAX_RUNNABLE_RECURRENCE_LAYERS
            && mixer.additional_layers.iter().all(|layer| {
                layer.input_dim == mixer.hidden_dim
                    && layer.hidden_dim == mixer.hidden_dim
                    && recurrent_layer_shapes_valid(
                        layer.mixer_kind,
                        layer.input_dim,
                        layer.hidden_dim,
                        &layer.input_weights,
                        &layer.recurrent_weights,
                        layer.seeded_tanh_projection.as_ref(),
                        &layer.hidden_bias,
                        layer.liv.as_ref(),
                        layer.gated_delta.as_ref(),
                        layer.state_matrix.as_ref(),
                        layer.ttt_hidden_state.as_ref(),
                        layer.rosa.as_ref(),
                        layer.jepa.as_ref(),
                        layer.jepa_ema.as_ref(),
                        layer.titans.as_ref(),
                        layer.rma.as_ref(),
                    )
            });
        let tensors_are_finite =
            mixer
                .embeddings
                .iter()
                .chain(&mixer.input_weights)
                .chain(&mixer.recurrent_weights)
                .chain(
                    mixer
                        .seeded_tanh_projection
                        .iter()
                        .flat_map(|projection| projection.parameters()),
                )
                .chain(&mixer.hidden_bias)
                .chain(mixer.liv.iter().flat_map(|liv| {
                    liv.input_projection
                        .iter()
                        .chain(&liv.convolution_weights)
                        .chain(&liv.output_projection)
                }))
                .chain(mixer.ttt_hidden_state.iter().flat_map(|ttt| {
                    ttt.qkv_projection
                        .iter()
                        .chain(&ttt.qkv_bias)
                        .chain(&ttt.decay_projection)
                        .chain(&ttt.decay_bias)
                        .chain(&ttt.update_projection)
                        .chain(std::iter::once(&ttt.update_bias))
                        .chain(&ttt.initial_state)
                }))
                .chain(
                    mixer
                        .rosa
                        .iter()
                        .flat_map(|rosa| rosa.embedding_zero.iter().chain(&rosa.embedding_one)),
                )
                .chain(mixer.jepa.iter().flat_map(|predictor| {
                    predictor
                        .w1
                        .iter()
                        .chain(&predictor.b1)
                        .chain(&predictor.w2)
                        .chain(&predictor.b2)
                }))
                .chain(mixer.jepa_ema.iter().flat_map(|predictor| {
                    predictor
                        .w1
                        .iter()
                        .chain(&predictor.b1)
                        .chain(&predictor.w2)
                        .chain(&predictor.b2)
                }))
                .chain(mixer.additional_layers.iter().flat_map(|layer| {
                    layer
                        .input_weights
                        .iter()
                        .chain(&layer.recurrent_weights)
                        .chain(
                            layer
                                .seeded_tanh_projection
                                .iter()
                                .flat_map(|projection| projection.parameters()),
                        )
                        .chain(&layer.hidden_bias)
                        .chain(layer.ttt_hidden_state.iter().flat_map(|ttt| {
                            ttt.qkv_projection
                                .iter()
                                .chain(&ttt.qkv_bias)
                                .chain(&ttt.decay_projection)
                                .chain(&ttt.decay_bias)
                                .chain(&ttt.update_projection)
                                .chain(std::iter::once(&ttt.update_bias))
                                .chain(&ttt.initial_state)
                        }))
                        .chain(
                            layer.rosa.iter().flat_map(|rosa| {
                                rosa.embedding_zero.iter().chain(&rosa.embedding_one)
                            }),
                        )
                        .chain(layer.liv.iter().flat_map(|liv| {
                            liv.input_projection
                                .iter()
                                .chain(&liv.convolution_weights)
                                .chain(&liv.output_projection)
                        }))
                        .chain(layer.jepa.iter().flat_map(|predictor| {
                            predictor
                                .w1
                                .iter()
                                .chain(&predictor.b1)
                                .chain(&predictor.w2)
                                .chain(&predictor.b2)
                        }))
                        .chain(layer.jepa_ema.iter().flat_map(|predictor| {
                            predictor
                                .w1
                                .iter()
                                .chain(&predictor.b1)
                                .chain(&predictor.w2)
                                .chain(&predictor.b2)
                        }))
                }))
                .chain(mixer.rosa_adapter.iter().flat_map(|adapter| {
                    adapter.embedding_zero.iter().chain(&adapter.embedding_one)
                }))
                .chain(mixer.moslora_adapter.iter().flat_map(|adapter| {
                    adapter
                        .input_factors
                        .iter()
                        .chain(&adapter.mixer)
                        .chain(&adapter.output_factors)
                }))
                .chain(
                    mixer
                        .sulora_adapter
                        .iter()
                        .flat_map(|adapter| adapter.subspaces.iter().chain(&adapter.router)),
                )
                .all(|value| value.is_finite())
                && mixer
                    .titans
                    .iter()
                    .chain(
                        mixer
                            .additional_layers
                            .iter()
                            .filter_map(|layer| layer.titans.as_ref()),
                    )
                    .all(|memory| memory.params_flat().iter().all(|value| value.is_finite()))
                && mixer
                    .rma
                    .iter()
                    .chain(
                        mixer
                            .additional_layers
                            .iter()
                            .filter_map(|layer| layer.rma.as_ref()),
                    )
                    .all(|memory| memory.params_flat().iter().all(|value| value.is_finite()));
        if !(1..=RECURRENT_EMBEDDING_DIM).contains(&mixer.embedding_dim)
            || !(1..=RECURRENT_HIDDEN_DIM).contains(&mixer.hidden_dim)
            || mixer.embeddings.len() != vocabulary_size * mixer.embedding_dim
            || !first_layer_valid
            || !additional_layers_valid
            || model.parameter_count() > MAX_RECURRENT_PARAMETER_COUNT
            || recurrent_parameters == 0
            || !tensors_are_finite
        {
            return Err(
                "Checkpoint recurrent mixer shape or values failed validation.".to_string(),
            );
        }
        if let Some(adapter) = mixer.adapter.as_ref() {
            adapter.validate(mixer.hidden_dim, mixer.hidden_dim)?;
        }
        if let Some(adapter) = mixer.moslora_adapter.as_ref() {
            adapter.validate(mixer.hidden_dim, mixer.hidden_dim)?;
        }
        if let Some(adapter) = mixer.sulora_adapter.as_ref() {
            adapter.validate(mixer.hidden_dim, mixer.hidden_dim)?;
        }
        if mixer.sulora_stack_position.is_some_and(|position| {
            mixer.sulora_adapter.is_none()
                || !(1..=mixer.additional_layers.len() + 1).contains(&position)
        }) {
            return Err("Checkpoint in-stack SuLoRA position must follow a recurrent block and remain within the configured stack.".into());
        }
        let enabled_adapter_count = usize::from(mixer.adapter.is_some())
            + usize::from(mixer.moslora_adapter.is_some())
            + usize::from(mixer.rosa_adapter.is_some())
            + usize::from(mixer.sulora_adapter.is_some());
        if mixer.adapter_order.len() != enabled_adapter_count
            || mixer
                .adapter_order
                .iter()
                .enumerate()
                .any(|(index, kind)| mixer.adapter_order[..index].contains(kind))
            || mixer.adapter_order.iter().any(|kind| match kind {
                PostStackAdapterKind::SeededLegacy => mixer.adapter.is_none(),
                PostStackAdapterKind::Rosa => mixer.rosa_adapter.is_none(),
                PostStackAdapterKind::MosLora => mixer.moslora_adapter.is_none(),
                PostStackAdapterKind::SuLora => mixer.sulora_adapter.is_none(),
            })
        {
            return Err(
                "Checkpoint post-stack adapter order must contain each enabled adapter exactly once."
                    .into(),
            );
        }
        if let Some(adapter) = mixer.rosa_adapter.as_ref() {
            adapter.validate(mixer.hidden_dim)?;
        }
    }
    Ok(())
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_path(label: &str) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let label_path = Path::new(label);
        let stem = label_path
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or(label);
        let suffix = label_path
            .extension()
            .and_then(|value| value.to_str())
            .map(|extension| format!(".{extension}"))
            .unwrap_or_default();
        std::env::temp_dir().join(format!(
            "seedcore-training-{stem}-{}-{nonce}{suffix}",
            std::process::id()
        ))
    }

    fn recurrent_test_model() -> SeededContextModel {
        SeededContextModel {
            seed: 0x5eed_c0de,
            rank: 2,
            context_length: 3,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![0.4, -0.3, 0.25, 0.2],
            bias: vec![0.1, -0.15, 0.05],
            ttt_e2e: false,
            recurrent: Some(initialize_recurrent_mixer(0x5eed_c0de, 3)),
            media_projectors: None,
            tokenizer: None,
        }
    }

    fn jepa_test_model() -> SeededContextModel {
        let composition = RecurrentCompositionConfig {
            embedding_dim: 2,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::JepaPredictor],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: Vec::new(),
        };
        let mut model = recurrent_test_model();
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            0x4a45_5041,
            model.vocabulary.len(),
            &composition,
        ));
        model
    }

    fn jepa_additional_layer_test_model() -> SeededContextModel {
        let composition = RecurrentCompositionConfig {
            embedding_dim: 2,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn, RunnableMixerKind::JepaPredictor],
            liv_convolution_widths: vec![None, None],
            ttt_hidden_state_configs: vec![None, None],
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: Vec::new(),
        };
        let mut model = recurrent_test_model();
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            0x4a45_5041_5354_414b,
            model.vocabulary.len(),
            &composition,
        ));
        model
    }

    #[test]
    fn jepa_layer_runs_inference_and_updates_through_ordinary_bptt() {
        let model = jepa_test_model();
        validate_model(&model).unwrap();
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: 0,
            target: 2,
        };
        let before_forward = recurrent_forward(&model, &example);
        assert_eq!(
            model.recurrent.as_ref().unwrap().mixer_kind,
            RunnableMixerKind::JepaPredictor
        );
        assert_eq!(before_forward.layer_caches.len(), 1);
        assert!(before_forward
            .readout_hidden
            .iter()
            .all(|value| value.is_finite()));

        let mut changed = model.clone();
        changed
            .recurrent
            .as_mut()
            .unwrap()
            .jepa
            .as_mut()
            .unwrap()
            .b2[0] += 0.75;
        let after_forward = recurrent_forward(&changed, &example);
        assert_ne!(before_forward.readout_hidden, after_forward.readout_hidden);
        assert_ne!(
            predict_next_symbols(&model, "ab", 3).unwrap(),
            predict_next_symbols(&changed, "ab", 3).unwrap(),
            "the active JEPA tensors must influence recurrent inference"
        );

        let before_parameters = model
            .recurrent
            .as_ref()
            .unwrap()
            .jepa
            .as_ref()
            .unwrap()
            .clone();
        let mut trained = model;
        train_recurrent_one_raw(&mut trained, &example, 0.03, None);
        let after_parameters = trained.recurrent.as_ref().unwrap().jepa.as_ref().unwrap();
        assert_ne!(
            &before_parameters, after_parameters,
            "ordinary CPU BPTT must update JEPA tensors"
        );
        assert!(after_parameters
            .w1
            .iter()
            .chain(&after_parameters.b1)
            .chain(&after_parameters.w2)
            .chain(&after_parameters.b2)
            .all(|value| value.is_finite()));
    }

    #[test]
    fn jepa_support_query_trace_has_gradients_and_updates_the_active_layer() {
        let mut model = jepa_test_model();
        model.ttt_e2e = true;
        let query = RecurrentExample {
            context_ids: vec![1, 2, 1, 2],
            context_bucket: 1,
            target: 1,
        };
        let gradient = crate::ttt_e2e::recurrent_loss_gradient(&model, &query, None);
        assert_eq!(gradient.len(), model.parameter_count());
        assert!(gradient.iter().all(|value| value.is_finite()));
        let mixer = model.recurrent.as_ref().unwrap();
        let jepa_start = model.coefficients.len() + model.bias.len() + mixer.embeddings.len();
        let jepa_end = jepa_start + mixer.jepa.as_ref().unwrap().params();
        assert!(gradient[jepa_start..jepa_end]
            .iter()
            .any(|value| value.abs() > 1e-8));

        let before = mixer.jepa.as_ref().unwrap().clone();
        train_recurrent_ttt_episode(&mut model, &query, 0.02, None);
        let after = model.recurrent.as_ref().unwrap().jepa.as_ref().unwrap();
        assert_ne!(
            &before, after,
            "support/query outer update must reach JEPA parameters"
        );
    }

    fn chimera_starter_test_model() -> SeededContextModel {
        let draft = crate::architecture::ArchitectureDraft::chimera_starter();
        let runnable = draft.runnable_architecture().expect("starter runnable");
        let composition = RecurrentCompositionConfig::from(&runnable);
        let mut model = recurrent_test_model();
        model.rank = composition.readout_rank;
        model.coefficients = vec![0.19; model.context_buckets * model.rank];
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            0xc41a_3e2a,
            model.vocabulary.len(),
            &composition,
        ));
        model
    }

    #[test]
    fn chimera_starter_bptt_trains_titans_rma_and_jepa_with_loss_decrease() {
        let mut model = chimera_starter_test_model();
        validate_model(&model).unwrap();
        let mixer = model.recurrent.as_ref().unwrap();
        // Starter order: StateMatrix, LIV, TTT, ROSA, GatedDelta, Titans,
        // RMA, JEPA (SuLoRA in-stack after block 3).
        let titans_before = mixer.additional_layers[4]
            .titans
            .as_ref()
            .expect("starter Titans layer")
            .params_flat();
        let rma_before = mixer.additional_layers[5]
            .rma
            .as_ref()
            .expect("starter RMA layer")
            .params_flat();
        let jepa_layer = &mixer.additional_layers[6];
        assert!(jepa_layer.jepa.is_some(), "JEPA kept in Chimera starter");
        assert!(jepa_layer.jepa_ema.is_some(), "JEPA EMA target present");
        assert_eq!(
            jepa_layer.jepa.as_ref().unwrap(),
            jepa_layer.jepa_ema.as_ref().unwrap(),
            "EMA target starts as a copy of the online predictor"
        );
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1, 2, 1],
            context_bucket: 0,
            target: 2,
        };
        let initial_loss = recurrent_cross_entropy_loss(&model, &example, None);
        for _ in 0..60 {
            train_recurrent_one_raw(&mut model, &example, 0.05, None);
        }
        let final_loss = recurrent_cross_entropy_loss(&model, &example, None);
        assert!(
            final_loss < initial_loss,
            "starter BPTT loss should decrease: {initial_loss} -> {final_loss}"
        );
        let mixer = model.recurrent.as_ref().unwrap();
        assert_ne!(
            titans_before,
            mixer.additional_layers[4]
                .titans
                .as_ref()
                .unwrap()
                .params_flat(),
            "Titans parameters must change under BPTT (gradient flows)"
        );
        assert_ne!(
            rma_before,
            mixer.additional_layers[5]
                .rma
                .as_ref()
                .unwrap()
                .params_flat(),
            "RMA parameters must change under BPTT (gradient flows)"
        );
        assert_ne!(
            mixer.additional_layers[6].jepa.as_ref().unwrap(),
            mixer.additional_layers[6].jepa_ema.as_ref().unwrap(),
            "JEPA EMA target must track the online predictor after BPTT steps"
        );
        validate_model(&model).unwrap();
    }

    #[test]
    fn titans_rma_jepa_ema_checkpoint_v34_round_trips_and_v33_remains_loadable() {
        let checkpoint = temporary_path("chimera-v34.seedcore.json");
        let legacy_checkpoint = temporary_path("jepa-v33-legacy.seedcore.json");
        let mut model = chimera_starter_test_model();
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: 1,
            target: 1,
        };
        // Train a few steps so online JEPA and its EMA copy diverge and
        // Titans/RMA params move away from initialization.
        for _ in 0..5 {
            train_recurrent_one_raw(&mut model, &example, 0.05, None);
        }
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        let layers = payload["recurrent"]["additional_layers"]
            .as_array()
            .unwrap();
        assert_eq!(layers[4]["mixer_kind"], "titans");
        assert_eq!(layers[4]["titans"]["mode"], "MAL");
        assert!(layers[4]["titans"]["params"].is_array());
        assert!(layers[4]["titans"]["state"].is_array());
        assert_eq!(layers[5]["mixer_kind"], "rma");
        assert_eq!(
            layers[5]["rma"]["slots"],
            crate::architecture::DEFAULT_RMA_SLOTS
        );
        assert!(layers[6]["jepa_ema_predictor"]["w1"].is_array());
        assert_eq!(
            load_checkpoint(&checkpoint).unwrap(),
            model,
            "v34 checkpoint must round-trip Titans/RMA/JEPA-EMA exactly"
        );

        // A v33 checkpoint (JEPA present, no Titans/RMA/EMA fields) loads
        // with the EMA restarted from the online predictor.
        let jepa_model = jepa_test_model();
        let mut legacy: serde_json::Value =
            serde_json::from_slice(&encode_checkpoint(&jepa_model).unwrap()).unwrap();
        legacy["version"] = json!(33);
        {
            let recurrent = legacy["recurrent"].as_object_mut().unwrap();
            recurrent.remove("jepa_ema_predictor");
            recurrent.remove("titans");
            recurrent.remove("rma");
        }
        for layer in legacy["recurrent"]["additional_layers"]
            .as_array_mut()
            .unwrap()
        {
            let object = layer.as_object_mut().unwrap();
            object.remove("jepa_ema_predictor");
            object.remove("titans");
            object.remove("rma");
        }
        std::fs::write(&legacy_checkpoint, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&legacy_checkpoint).unwrap(), jepa_model);

        // Titans in a pre-v34 payload is rejected, not silently dropped.
        let mut downgraded = payload.clone();
        downgraded["version"] = json!(33);
        std::fs::write(&legacy_checkpoint, serde_json::to_vec(&downgraded).unwrap()).unwrap();
        assert!(load_checkpoint(&legacy_checkpoint)
            .unwrap_err()
            .contains("v34"));
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(legacy_checkpoint);
    }

    #[test]
    fn jepa_auxiliary_gradient_matches_finite_differences() {
        let model = jepa_test_model();
        let mixer = model.recurrent.as_ref().unwrap();
        let predictor = mixer.jepa.as_ref().unwrap();
        let ema = mixer.jepa_ema.as_ref().unwrap();
        let inputs = vec![
            vec![0.3, -0.2],
            vec![-0.1, 0.4],
            vec![0.2, 0.2],
            vec![-0.3, 0.1],
        ];
        let outputs = vec![
            vec![0.2, -0.1, 0.05],
            vec![-0.15, 0.25, 0.1],
            vec![0.05, 0.05, -0.2],
            vec![0.3, -0.05, 0.15],
        ];
        let (loss, gradients) = jepa_auxiliary_output_gradients(predictor, ema, &inputs, &outputs);
        assert!(loss.is_finite() && loss > 0.0);
        let epsilon = 1.0e-3;
        for time in 0..outputs.len() {
            for state in 0..outputs[time].len() {
                let mut plus = outputs.clone();
                let mut minus = outputs.clone();
                plus[time][state] += epsilon;
                minus[time][state] -= epsilon;
                let numeric = (jepa_auxiliary_output_gradients(predictor, ema, &inputs, &plus).0
                    - jepa_auxiliary_output_gradients(predictor, ema, &inputs, &minus).0)
                    / (2.0 * epsilon);
                assert!(
                    (gradients[time][state] - numeric).abs() < 1.0e-3,
                    "JEPA aux gradient[{time}][{state}] {} vs finite difference {numeric}",
                    gradients[time][state]
                );
            }
        }
    }

    #[test]
    fn jepa_latent_prediction_improves_and_sigreg_resists_collapse() {
        // Latent prediction: auxiliary loss (online vs EMA next-step target
        // + SIGReg) decreases under ordinary BPTT on a repeated example.
        let mut model = jepa_test_model();
        // Perturb the online predictor away from its EMA target so the
        // auxiliary objective has a real latent-prediction error to reduce
        // (at initialization EMA == online and the error is near zero).
        model.recurrent.as_mut().unwrap().jepa.as_mut().unwrap().b2[0] += 0.5;
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1, 2],
            context_bucket: 0,
            target: 2,
        };
        // Latent prediction error: MSE between online output o_t and the
        // EMA target's next-step output (the SIGReg term is a near-constant
        // moment penalty at this scale, so it is measured separately below).
        let aux_loss = |model: &SeededContextModel| {
            let forward = recurrent_forward(model, &example);
            let mixer = model.recurrent.as_ref().unwrap();
            let ema = mixer.jepa_ema.as_ref().unwrap();
            let inputs = &forward.layer_caches[0].inputs;
            let outputs = &forward.layer_caches[0].mixer_outputs;
            let mut ema_outputs = Vec::new();
            let mut previous = vec![0.0; ema.state_dim];
            for input in inputs {
                let output = ema.predict(&previous, input);
                previous = output.clone();
                ema_outputs.push(output);
            }
            let pairs = outputs.len() - 1;
            (0..pairs)
                .map(|time| {
                    outputs[time]
                        .iter()
                        .zip(&ema_outputs[time + 1])
                        .map(|(online, target)| (online - target) * (online - target))
                        .sum::<f32>()
                        / outputs[time].len() as f32
                })
                .sum::<f32>()
                / pairs as f32
        };
        let initial_aux = aux_loss(&model);
        for _ in 0..80 {
            train_recurrent_one_raw(&mut model, &example, 0.05, None);
        }
        let final_aux = aux_loss(&model);
        assert!(
            final_aux < initial_aux,
            "JEPA latent prediction error should improve: {initial_aux} -> {final_aux}"
        );
        // Predicted states have not collapsed to a constant.
        let forward = recurrent_forward(&model, &example);
        let outputs = &forward.layer_caches[0].mixer_outputs;
        let dim = outputs[0].len();
        let mean_variance = (0..dim)
            .map(|state| {
                let mean =
                    outputs.iter().map(|output| output[state]).sum::<f32>() / outputs.len() as f32;
                outputs
                    .iter()
                    .map(|output| (output[state] - mean) * (output[state] - mean))
                    .sum::<f32>()
                    / outputs.len() as f32
            })
            .sum::<f32>()
            / dim as f32;
        assert!(
            mean_variance > 1.0e-6,
            "JEPA predicted-state variance collapsed: {mean_variance}"
        );

        // SIGReg ablation at the gradient level: with a zero EMA target the
        // MSE term alone shrinks a small-variance output batch toward zero;
        // the SIGReg term measurably resists that shrinkage.
        let predictor = StatePredictor {
            state_dim: 3,
            input_dim: 2,
            hid: 2,
            residual: false,
            w1: vec![0.0; 2 * 5],
            b1: vec![0.0; 2],
            w2: vec![0.0; 3 * 2],
            b2: vec![0.0; 3],
        };
        let inputs = vec![vec![0.0, 0.0]; 4];
        let outputs = vec![
            vec![0.10, -0.05, 0.02],
            vec![-0.08, 0.06, -0.03],
            vec![0.04, 0.03, -0.06],
            vec![-0.02, -0.04, 0.05],
        ];
        let variance = |batch: &[Vec<f32>]| {
            (0..3)
                .map(|state| {
                    let mean = batch.iter().map(|row| row[state]).sum::<f32>() / batch.len() as f32;
                    batch
                        .iter()
                        .map(|row| (row[state] - mean) * (row[state] - mean))
                        .sum::<f32>()
                        / batch.len() as f32
                })
                .sum::<f32>()
                / 3.0
        };
        let (_, gradients) =
            jepa_auxiliary_output_gradients(&predictor, &predictor, &inputs, &outputs);
        let step = 2.0;
        let with_sigreg: Vec<Vec<f32>> = outputs
            .iter()
            .zip(&gradients)
            .map(|(row, gradient)| {
                row.iter()
                    .zip(gradient)
                    .map(|(value, gradient)| value - step * gradient)
                    .collect()
            })
            .collect();
        // MSE-only gradient toward the zero EMA target (no SIGReg).
        let mse_scale = JEPA_AUXILIARY_LOSS_WEIGHT * 2.0 / (3.0 * 3.0);
        let without_sigreg: Vec<Vec<f32>> = outputs
            .iter()
            .enumerate()
            .map(|(time, row)| {
                row.iter()
                    .map(|value| {
                        let gradient = if time < 3 { mse_scale * value } else { 0.0 };
                        value - step * gradient
                    })
                    .collect()
            })
            .collect();
        assert!(
            variance(&with_sigreg) > variance(&without_sigreg),
            "SIGReg should resist variance collapse: {} vs {}",
            variance(&with_sigreg),
            variance(&without_sigreg)
        );
    }

    #[test]
    fn titans_modes_and_rma_first_layer_train_through_bptt() {
        for mode in [
            crate::titans::TitansMode::Mal,
            crate::titans::TitansMode::Mag,
            crate::titans::TitansMode::Mac,
        ] {
            let composition = RecurrentCompositionConfig {
                embedding_dim: 3,
                hidden_dim: 3,
                readout_rank: 2,
                mixer_kinds: vec![RunnableMixerKind::Titans, RunnableMixerKind::Rma],
                liv_convolution_widths: vec![None, None],
                ttt_hidden_state_configs: vec![None, None],
                titans_configs: vec![Some(TitansLayerConfig { mode }), None],
                rma_configs: vec![None, Some(RmaLayerConfig { slots: 8 })],
                adapter: None,
                moslora_adapter: None,
                sulora_adapter: None,
                sulora_stack_position: None,
                rosa_adapter: false,
                rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
                adapter_order: Vec::new(),
            };
            composition.validate().unwrap();
            let mut model = recurrent_test_model();
            model.recurrent = Some(initialize_recurrent_mixer_with_composition(
                0x717a_6e73,
                model.vocabulary.len(),
                &composition,
            ));
            validate_model(&model).unwrap();
            let titans_before = model
                .recurrent
                .as_ref()
                .unwrap()
                .titans
                .as_ref()
                .unwrap()
                .params_flat();
            let example = RecurrentExample {
                context_ids: vec![1, 2, 1],
                context_bucket: 0,
                target: 2,
            };
            train_recurrent_one_raw(&mut model, &example, 0.03, None);
            assert_ne!(
                titans_before,
                model
                    .recurrent
                    .as_ref()
                    .unwrap()
                    .titans
                    .as_ref()
                    .unwrap()
                    .params_flat(),
                "Titans {mode:?} parameters must update under BPTT"
            );
            assert_eq!(
                model
                    .recurrent
                    .as_ref()
                    .unwrap()
                    .titans
                    .as_ref()
                    .unwrap()
                    .config()
                    .mode,
                mode
            );
        }
    }

    #[test]
    fn jepa_checkpoint_v34_round_trips_and_v32_without_jepa_remains_loadable() {
        let checkpoint = temporary_path("jepa-v33.seedcore.json");
        let stacked_checkpoint = temporary_path("jepa-stacked-v33.seedcore.json");
        let legacy_checkpoint = temporary_path("jepa-legacy-v32.seedcore.json");
        let malformed_checkpoint = temporary_path("jepa-malformed.seedcore.json");
        let model = jepa_test_model();
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert!(payload["recurrent"]["jepa_predictor"]["w1"].is_array());
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), model);

        let stacked_model = jepa_additional_layer_test_model();
        save_checkpoint(&stacked_checkpoint, &stacked_model).unwrap();
        let stacked_payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&stacked_checkpoint).unwrap()).unwrap();
        assert!(
            stacked_payload["recurrent"]["additional_layers"][0]["jepa_predictor"]["w1"].is_array()
        );
        assert_eq!(load_checkpoint(&stacked_checkpoint).unwrap(), stacked_model);

        let mut malformed = payload.clone();
        malformed["recurrent"]["jepa_predictor"]["w1"] = json!([0.0]);
        std::fs::write(
            &malformed_checkpoint,
            serde_json::to_vec(&malformed).unwrap(),
        )
        .unwrap();
        assert!(load_checkpoint(&malformed_checkpoint)
            .unwrap_err()
            .contains("JEPA EMA dimensions do not match"));

        let legacy_model = recurrent_test_model();
        let mut legacy: serde_json::Value =
            serde_json::from_slice(&encode_checkpoint(&legacy_model).unwrap()).unwrap();
        legacy["version"] = json!(32);
        legacy["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("jepa_predictor");
        if let Some(layers) = legacy["recurrent"]["additional_layers"].as_array_mut() {
            for layer in layers {
                layer.as_object_mut().unwrap().remove("jepa_predictor");
            }
        }
        std::fs::write(&legacy_checkpoint, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&legacy_checkpoint).unwrap(), legacy_model);
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(stacked_checkpoint);
        let _ = std::fs::remove_file(legacy_checkpoint);
        let _ = std::fs::remove_file(malformed_checkpoint);
    }

    #[test]
    fn model_projection_basis_scheme_comparison_runs_on_recurrent_model_shape() {
        let model = recurrent_test_model();
        let report = model
            .compare_projection_basis_approximation_schemes(8, 0x1234)
            .unwrap();
        let hidden_dim = model.recurrent.as_ref().unwrap().hidden_dim;
        assert_eq!(report.input_width, hidden_dim);
        assert_eq!(report.output_width, model.rank);
        assert_eq!(report.reports.len(), 7);
    }

    #[test]
    fn projection_memory_budget_plan_and_generation_report_actual_payload() {
        let model = recurrent_test_model();
        let hidden_dim = model.recurrent.as_ref().unwrap().hidden_dim;
        let bytes_per_row = model.rank * std::mem::size_of::<f32>();
        let plan = super::plan_projection_row_block_for_budget(&model, bytes_per_row * 2).unwrap();
        assert_eq!(plan.row_block, 2.min(hidden_dim));
        assert!(plan.budget_satisfied);
        assert!(plan.transient_projection_bytes <= bytes_per_row * 2);

        let generated = super::generate_text_with_projection_memory_budget(
            &model,
            "a",
            6,
            1.0,
            19,
            bytes_per_row,
        )
        .unwrap();
        assert_eq!(generated.plan.row_block, 1);
        assert_eq!(generated.plan.transient_projection_bytes, bytes_per_row);
        let direct =
            super::generate_text_with_projection_row_block(&model, "a", 6, 1.0, 19, 1).unwrap();
        assert_eq!(generated.text, direct);

        let undersized = super::plan_projection_row_block_for_budget(&model, 0).unwrap();
        assert!(!undersized.budget_satisfied);
        assert_eq!(undersized.row_block, 1);
    }

    #[test]
    fn recurrent_projection_row_block_prediction_matches_default() {
        let model = recurrent_test_model();
        let default = super::predict_next_symbols(&model, "ab", 3).unwrap();
        let blocked =
            super::predict_next_symbols_with_projection_row_block(&model, "ab", 3, 2).unwrap();
        assert_eq!(default.len(), blocked.len());
        for ((left_token, left_p), (right_token, right_p)) in default.iter().zip(&blocked) {
            assert_eq!(left_token, right_token);
            assert!(
                (left_p - right_p).abs() <= 1e-5,
                "prob mismatch: {left_p} vs {right_p}"
            );
        }
    }

    #[test]
    fn recurrent_projection_row_block_generation_matches_default_and_reports_payload() {
        let model = recurrent_test_model();
        let default = super::generate_text(&model, "a", 12, 1.0, 42).unwrap();
        let blocked =
            super::generate_text_with_projection_row_block(&model, "a", 12, 1.0, 42, 2).unwrap();
        assert_eq!(default, blocked);
        let report =
            super::benchmark_recurrent_projection_row_block_generation(&model, "a", 8, 1.0, 42, 2)
                .unwrap();
        assert!(report.output_matches);
        assert_eq!(report.row_block, 2);
        assert!(report.row_block_payload_bytes <= report.dense_projection_f32_payload_bytes);
    }

    #[test]
    fn projection_basis_row_block_matches_on_the_fly() {
        let model = recurrent_test_model();
        let hidden_dim = model.recurrent.as_ref().unwrap().hidden_dim;
        let hidden = (0..hidden_dim)
            .map(|i| (i as f32 * 0.1) - 0.2)
            .collect::<Vec<_>>();
        let on_the_fly = super::projection_basis_features_on_the_fly(&model, &hidden).unwrap();
        let blocked = super::projection_basis_features_with_row_block(&model, &hidden, 3).unwrap();
        assert_eq!(on_the_fly.len(), model.rank);
        assert_eq!(blocked.len(), model.rank);
        for (a, b) in on_the_fly.iter().zip(&blocked) {
            assert!((a - b).abs() <= 1e-5, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn projection_basis_row_block_benchmark_reports_match() {
        let model = recurrent_test_model();
        let report = model.benchmark_projection_row_block(3).unwrap();
        assert_eq!(report.rank, model.rank);
        assert!(report.hidden_dim > 0);
        assert!(report.max_difference <= 1e-5);
        assert!(report.row_block_payload_bytes <= report.dense_projection_f32_payload_bytes);
    }

    #[test]
    fn recurrent_projection_row_block_logits_match_default() {
        let model = recurrent_test_model();
        let hidden_dim = model.recurrent.as_ref().unwrap().hidden_dim;
        let hidden = (0..hidden_dim)
            .map(|i| ((i as f32 * 0.17).cos() * 0.25) - 0.1)
            .collect::<Vec<_>>();
        let context_bucket = 0usize % model.context_buckets.max(1);
        let default = super::recurrent_readout_logits(&model, context_bucket, &hidden, None);
        let blocked = super::recurrent_readout_logits_with_projection_row_block(
            &model,
            context_bucket,
            &hidden,
            None,
            3,
        )
        .unwrap();
        assert_eq!(default.len(), blocked.len());
        for (a, b) in default.iter().zip(&blocked) {
            assert!((a - b).abs() <= 1e-5, "logit mismatch: {a} vs {b}");
        }
        let probs_default = {
            let mut logits = default.clone();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0;
            for l in &mut logits {
                *l = (*l - max).exp();
                total += *l;
            }
            for l in &mut logits {
                *l /= total;
            }
            logits
        };
        let probs_blocked = super::recurrent_probabilities_with_projection_row_block(
            &model,
            context_bucket,
            &hidden,
            3,
        )
        .unwrap();
        for (a, b) in probs_default.iter().zip(&probs_blocked) {
            assert!((a - b).abs() <= 1e-5, "prob mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn recurrent_projection_row_block_readout_benchmark_reports_match() {
        let model = recurrent_test_model();
        let report = model
            .benchmark_recurrent_projection_row_block_readout(3, 4)
            .unwrap();
        assert_eq!(report.rank, model.rank);
        assert!(report.hidden_dim > 0);
        assert!(report.context_buckets_evaluated > 0);
        assert!(report.max_probability_difference <= 1e-5);
        assert!(report.row_block_payload_bytes <= report.dense_projection_f32_payload_bytes);
    }

    #[test]
    fn storage_profile_separates_seeded_readout_from_learned_tensors() {
        let recurrent = recurrent_test_model();
        let profile = recurrent.seed_weight_storage_profile();
        let hidden_projection = recurrent
            .recurrent
            .as_ref()
            .unwrap()
            .hidden_dim
            .saturating_mul(recurrent.rank);
        let output_projection = recurrent
            .context_buckets
            .saturating_mul(recurrent.vocabulary.len())
            .saturating_mul(recurrent.rank);
        let generated = hidden_projection + output_projection;
        let learned_readout = recurrent.coefficients.len() + recurrent.bias.len();

        assert_eq!(profile.seed_payload_bytes, std::mem::size_of::<u64>());
        assert_eq!(profile.generated_readout_trits, generated);
        assert_eq!(
            profile.readout_packed_ternary_equivalent_bytes,
            generated.div_ceil(5)
        );
        assert_eq!(
            profile.readout_dense_f32_equivalent_bytes,
            generated * std::mem::size_of::<f32>()
        );
        assert_eq!(
            profile.learned_readout_f32_bytes,
            learned_readout * std::mem::size_of::<f32>()
        );
        assert_eq!(
            profile.learned_other_f32_bytes,
            (recurrent.parameter_count() - learned_readout) * std::mem::size_of::<f32>()
        );
        assert_eq!(
            profile.learned_total_f32_bytes,
            recurrent.parameter_count() * std::mem::size_of::<f32>()
        );

        let mut hashed = recurrent.clone();
        hashed.recurrent = None;
        assert_eq!(
            hashed.seed_weight_storage_profile().generated_readout_trits,
            output_projection
        );
    }

    fn compact_tanh_test_model() -> SeededContextModel {
        let mut model = recurrent_test_model();
        let architecture = RecurrentCompositionConfig::from(RecurrentArchitectureConfig::default());
        model.recurrent = Some(
            initialize_recurrent_mixer_with_composition_and_projection_mode(
                0x5eed_c0de,
                model.vocabulary.len(),
                &architecture,
                TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
            ),
        );
        model
    }

    fn stacked_tanh_test_model(projection_mode: TanhRnnProjectionMode) -> SeededContextModel {
        let mut model = recurrent_test_model();
        let mut architecture =
            RecurrentCompositionConfig::from(RecurrentArchitectureConfig::default());
        architecture.mixer_kinds.push(RunnableMixerKind::TanhRnn);
        model.recurrent = Some(
            initialize_recurrent_mixer_with_composition_and_projection_mode(
                model.seed,
                model.vocabulary.len(),
                &architecture,
                projection_mode,
            ),
        );
        model
    }

    #[test]
    fn compact_evaluation_cache_preserves_per_example_metrics() {
        let model = compact_tanh_test_model();
        let examples = vec![
            RecurrentExample {
                context_ids: vec![1, 2, 1],
                context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
                target: 2,
            },
            RecurrentExample {
                context_ids: vec![2, 1, 2],
                context_bucket: context_bucket(&[2, 1, 2], 3, 2, 3),
                target: 0,
            },
            RecurrentExample {
                context_ids: vec![1, 1, 2],
                context_bucket: context_bucket(&[1, 1, 2], 3, 2, 3),
                target: 1,
            },
        ];
        let actual = evaluate_recurrent(&model, &examples);

        let mut loss = 0.0;
        let mut correct = 0usize;
        for example in &examples {
            let probabilities = recurrent_probabilities(&model, &example.context_ids);
            loss -= probabilities[example.target].max(1e-12).ln();
            let predicted = probabilities
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map_or(0, |(index, _)| index);
            correct += usize::from(predicted == example.target);
        }
        let expected = (
            loss / examples.len() as f32,
            correct as f32 * 100.0 / examples.len() as f32,
        );
        assert_eq!(actual, expected);
    }

    #[test]
    fn seeded_tanh_rnn_projection_reconstructs_dense_initialization_and_reports_raw_storage() {
        let dense = recurrent_test_model();
        let compact = compact_tanh_test_model();
        validate_model(&compact).unwrap();

        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
            target: 2,
        };
        let dense_forward = recurrent_forward(&dense, &example);
        let compact_forward = recurrent_forward(&compact, &example);
        assert_eq!(dense_forward.hidden_states, compact_forward.hidden_states);
        assert_eq!(dense_forward.logits, compact_forward.logits);
        assert!(matches!(
            dense_forward.layer_caches[0].cache,
            RecurrentLayerCache::TanhRnn(None)
        ));
        assert!(matches!(
            compact_forward.layer_caches[0].cache,
            RecurrentLayerCache::TanhRnn(Some(_))
        ));
        let inference_cache = RecurrentTanhRnnInferenceCache::from_model(&compact).unwrap();
        let mut ttt_model = compact.clone();
        ttt_model.ttt_e2e = true;
        assert!(
            RecurrentTanhRnnInferenceCache::from_model(&ttt_model).is_none(),
            "TTT-generated projections are context-local and cannot share an inference cache"
        );
        assert_eq!(
            recurrent_base_probabilities(&compact, &[1, 2, 1]),
            recurrent_base_probabilities_with_projection_cache(
                &compact,
                &[1, 2, 1],
                Some(&inference_cache)
            ),
            "reusing a projection cache should preserve the uncached compact forward"
        );
        assert_eq!(
            generate_text(&dense, "seeded", 16, 0.8, 0x1234).unwrap(),
            generate_text(&compact, "seeded", 16, 0.8, 0x1234).unwrap(),
            "compact reconstruction and dense storage should produce identical deterministic output"
        );

        let mixer = compact.recurrent.as_ref().unwrap();
        let dense_mixer = dense.recurrent.as_ref().unwrap();
        if let RecurrentLayerCache::TanhRnn(Some(cache)) = &compact_forward.layer_caches[0].cache {
            assert_eq!(
                cache.input_weights.as_slice(),
                dense_mixer.input_weights.as_slice()
            );
            assert_eq!(
                cache.recurrent_weights.as_slice(),
                dense_mixer.recurrent_weights.as_slice()
            );
        } else {
            panic!("compact forward should retain its transient projection cache");
        }
        assert!(mixer.input_weights.is_empty());
        assert!(mixer.recurrent_weights.is_empty());
        assert!(mixer.seeded_tanh_projection.is_some());
        let profile = compact.seed_weight_storage_profile();
        assert_eq!(
            profile.generated_tanh_rnn_projection_weights,
            16 * 8 + 16 * 16
        );
        assert_eq!(
            profile.tanh_rnn_projection_seed_bytes,
            std::mem::size_of::<u64>()
        );
        assert_eq!(
            profile.tanh_rnn_projection_residual_f32_bytes,
            56 * std::mem::size_of::<f32>()
        );
        assert_eq!(
            profile.tanh_rnn_projection_dense_f32_equivalent_bytes,
            (16 * 8 + 16 * 16) * std::mem::size_of::<f32>()
        );
        assert!(
            profile.tanh_rnn_projection_compact_payload_bytes
                < profile.tanh_rnn_projection_dense_f32_equivalent_bytes
        );
        assert!(compact.parameter_count() < dense.parameter_count());
        assert!(benchmark_seeded_tanh_rnn_projection_inference(&dense, 1)
            .unwrap()
            .is_none());
        let mut residual_compact = compact.clone();
        let seeded_projection = residual_compact
            .recurrent
            .as_mut()
            .unwrap()
            .seeded_tanh_projection
            .as_mut()
            .unwrap();
        seeded_projection.input_right.fill(0.015);
        seeded_projection.recurrent_right.fill(-0.01);
        validate_model(&residual_compact).unwrap();
        let benchmark = benchmark_seeded_tanh_rnn_projection_inference(&residual_compact, 4)
            .unwrap()
            .unwrap();
        assert_eq!(benchmark.contexts, 4);
        assert_eq!(benchmark.iterations, 4);
        assert!(benchmark.compact_projection_cache_reused_across_contexts);
        assert!(benchmark
            .compact_projection_cache_build_milliseconds
            .is_finite());
        assert!(benchmark.compact_projection_cache_build_milliseconds >= 0.0);
        assert_eq!(
            benchmark.compact_transient_projection_cache_f32_bytes,
            profile.tanh_rnn_projection_dense_f32_equivalent_bytes
        );
        assert!(benchmark.compact_contexts_per_second.is_finite());
        assert!(benchmark.dense_contexts_per_second.is_finite());
        assert!(benchmark.maximum_base_probability_difference <= 1e-6);
        let incremental = benchmark
            .incremental_generation
            .as_ref()
            .expect("plain tanh-RNN supports the incremental-generation benchmark");
        assert_eq!(incremental.contexts, 4);
        assert_eq!(incremental.prompt_tokens, 1);
        assert_eq!(incremental.generated_tokens_per_context, 2);
        assert_eq!(
            incremental.state_f32_bytes,
            2 * 16 * std::mem::size_of::<f32>()
        );
        assert_eq!(
            incremental.projection_cache_f32_bytes,
            profile.tanh_rnn_projection_dense_f32_equivalent_bytes
        );
        assert!(incremental.projection_cache_build_milliseconds.is_finite());
        assert_eq!(
            incremental.projection_cache_build_milliseconds,
            benchmark.compact_projection_cache_build_milliseconds
        );
        assert!(incremental.full_recompute_tokens_per_second.is_finite());
        assert!(incremental.incremental_tokens_per_second.is_finite());
        assert!(incremental.maximum_probability_difference <= 1e-6);
        let regeneration = benchmark
            .on_demand_projection_reconstruction
            .as_ref()
            .expect("eligible compact tanh-RNN should benchmark on-demand reconstruction");
        assert_eq!(regeneration.contexts, 4);
        assert_eq!(regeneration.iterations, 4);
        assert_eq!(regeneration.transient_projection_cache_f32_bytes, 0);
        assert_eq!(
            regeneration.recurrent_state_f32_bytes,
            incremental.state_f32_bytes
        );
        assert!(regeneration.elapsed_milliseconds.is_finite());
        assert!(regeneration.contexts_per_second.is_finite());
        assert!(regeneration.maximum_probability_difference <= 1e-6);
        let capped_benchmark =
            benchmark_seeded_tanh_rnn_projection_inference(&residual_compact, 10)
                .unwrap()
                .unwrap();
        assert_eq!(capped_benchmark.iterations, 10);
        assert_eq!(
            capped_benchmark
                .on_demand_projection_reconstruction
                .as_ref()
                .unwrap()
                .iterations,
            8
        );
        let mut ttt_compact = residual_compact.clone();
        ttt_compact.ttt_e2e = true;
        assert!(
            recurrent_base_probabilities_with_on_demand_projection_reconstruction(
                &ttt_compact,
                &[1, 2, 1]
            )
            .is_none()
        );
        assert!(
            recurrent_base_probabilities_with_on_demand_projection_reconstruction(
                &moslora_test_model(),
                &[1, 2, 1]
            )
            .is_none()
        );
        let dense_generation = benchmark_incremental_tanh_rnn_generation(&dense, 1)
            .unwrap()
            .unwrap();
        assert_eq!(dense_generation.generated_tokens_per_context, 2);
        assert_eq!(dense_generation.projection_cache_f32_bytes, 0);
        assert_eq!(dense_generation.projection_cache_build_milliseconds, 0.0);
        assert!(dense_generation.maximum_probability_difference <= 1e-6);
        assert!(
            benchmark_incremental_tanh_rnn_generation(&moslora_test_model(), 1)
                .unwrap()
                .is_none()
        );
        let mut ttt_model = dense.clone();
        ttt_model.ttt_e2e = true;
        assert!(benchmark_incremental_tanh_rnn_generation(&ttt_model, 1)
            .unwrap()
            .is_none());
        let mut single_context_step = dense.clone();
        single_context_step.context_length = 1;
        assert!(
            benchmark_incremental_tanh_rnn_generation(&single_context_step, 1)
                .unwrap()
                .is_none()
        );
        assert!(benchmark_incremental_tanh_rnn_generation(&dense, 0).is_err());
        assert!(benchmark_incremental_tanh_rnn_generation(&dense, 257).is_err());
        assert!(benchmark_seeded_tanh_rnn_projection_inference(&compact, 0).is_err());
        assert!(benchmark_seeded_tanh_rnn_projection_inference(&compact, 257).is_err());
    }

    #[test]
    fn incremental_tanh_benchmark_reports_stacked_state_and_projection_cache_payloads() {
        for projection_mode in [
            TanhRnnProjectionMode::Dense,
            TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
        ] {
            let model = stacked_tanh_test_model(projection_mode);
            let benchmark = benchmark_incremental_tanh_rnn_generation(&model, 1)
                .unwrap()
                .expect("adapter-free tanh-RNN stack should be benchmark eligible");
            let mixer = model.recurrent.as_ref().unwrap();
            let readout_hidden_dim = mixer
                .additional_layers
                .last()
                .map_or(mixer.hidden_dim, |layer| layer.hidden_dim);
            let state_f32_count = mixer.hidden_dim
                + mixer
                    .additional_layers
                    .iter()
                    .map(|layer| layer.hidden_dim)
                    .sum::<usize>()
                + readout_hidden_dim;
            assert_eq!(
                benchmark.state_f32_bytes,
                state_f32_count * std::mem::size_of::<f32>()
            );
            let projection_cache = RecurrentTanhRnnInferenceCache::from_model(&model);
            assert_eq!(
                benchmark.projection_cache_f32_bytes,
                projection_cache
                    .as_ref()
                    .map_or(0, |cache| cache.f32_payload_bytes())
            );
            assert_eq!(
                benchmark.projection_cache_f32_bytes,
                model
                    .seed_weight_storage_profile()
                    .tanh_rnn_projection_dense_f32_equivalent_bytes
            );
            if projection_mode == TanhRnnProjectionMode::Dense {
                assert_eq!(benchmark.projection_cache_build_milliseconds, 0.0);
            } else {
                assert!(benchmark.projection_cache_build_milliseconds.is_finite());
                assert!(benchmark.projection_cache_build_milliseconds >= 0.0);
            }
            assert!(benchmark.maximum_probability_difference <= 1e-6);
            assert!(benchmark.full_recompute_tokens_per_second.is_finite());
            assert!(benchmark.incremental_tokens_per_second.is_finite());
        }
    }

    #[test]
    fn seeded_tanh_rnn_residuals_train_trace_and_round_trip_without_breaking_v30_dense_checkpoints()
    {
        let mut compact = compact_tanh_test_model();
        let before = compact.clone();
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
            target: 1,
        };
        let before_projection = before
            .recurrent
            .as_ref()
            .unwrap()
            .seeded_tanh_projection
            .as_ref()
            .unwrap();
        train_recurrent_one(&mut compact, &example, 0.04);
        let trained_projection = compact
            .recurrent
            .as_ref()
            .unwrap()
            .seeded_tanh_projection
            .as_ref()
            .unwrap();
        assert_eq!(trained_projection.seed, before_projection.seed);
        assert_ne!(
            trained_projection.input_right,
            before_projection.input_right
        );
        assert_ne!(
            trained_projection.recurrent_right,
            before_projection.recurrent_right
        );

        let parameters = trainable_parameter_vector(&compact);
        let gradients = crate::ttt_e2e::recurrent_loss_gradient(&compact, &example, None);
        assert_eq!(gradients.len(), parameters.len());
        assert!(gradients.iter().all(|gradient| gradient.is_finite()));
        let projection_start = compact.coefficients.len()
            + compact.bias.len()
            + compact.recurrent.as_ref().unwrap().embeddings.len();
        let projection_end = projection_start + trained_projection.parameter_count();
        assert!(gradients[projection_start..projection_end]
            .iter()
            .any(|gradient| gradient.abs() > 1e-8));

        let checkpoint = temporary_path("seeded-tanh-projection-v31.json");
        save_checkpoint(&checkpoint, &compact).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(
            payload["recurrent"]["seeded_tanh_projection"]["generator_version"],
            1
        );
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), compact);
        let downgraded_checkpoint = temporary_path("seeded-tanh-projection-downgraded-v30.json");
        let mut downgraded_payload = payload.clone();
        downgraded_payload["version"] = json!(30);
        std::fs::write(
            &downgraded_checkpoint,
            serde_json::to_vec(&downgraded_payload).unwrap(),
        )
        .unwrap();
        assert!(load_checkpoint(&downgraded_checkpoint).is_err());
        let _ = std::fs::remove_file(downgraded_checkpoint);
        let _ = std::fs::remove_file(&checkpoint);

        let dense = recurrent_test_model();
        let dense_checkpoint = temporary_path("dense-tanh-projection-v30.json");
        let mut legacy_payload: Value =
            serde_json::from_slice(&encode_checkpoint(&dense).unwrap()).unwrap();
        legacy_payload["version"] = json!(30);
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("seeded_tanh_projection");
        std::fs::write(
            &dense_checkpoint,
            serde_json::to_vec(&legacy_payload).unwrap(),
        )
        .unwrap();
        assert_eq!(load_checkpoint(&dense_checkpoint).unwrap(), dense);
        let _ = std::fs::remove_file(dense_checkpoint);
    }

    fn scalar_liv_mixer() -> LivConvolutionMixer {
        LivConvolutionMixer {
            input_projection: vec![0.6, -0.2, 0.8],
            convolution_width: 3,
            convolution_weights: vec![0.7, -0.3, 0.5],
            output_projection: vec![0.9],
        }
    }

    fn liv_width_test_model(convolution_width: usize) -> SeededContextModel {
        let seed = 0x51a7_1eaf;
        let config = RecurrentCompositionConfig {
            embedding_dim: 2,
            hidden_dim: 2,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::LivConvolution],
            liv_convolution_widths: vec![Some(convolution_width)],
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: Vec::new(),
        };
        let mut model = SeededContextModel {
            seed,
            rank: 2,
            context_length: 5,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![0.22, -0.17, 0.13, 0.19],
            bias: vec![0.08, -0.11, 0.04],
            ttt_e2e: false,
            recurrent: Some(initialize_recurrent_mixer_with_composition(
                seed, 3, &config,
            )),
            media_projectors: None,
            tokenizer: None,
        };
        let liv = model.recurrent.as_mut().unwrap().liv.as_mut().unwrap();
        liv.input_projection.fill(0.15);
        liv.convolution_weights.fill(0.08);
        liv.output_projection.fill(0.2);
        let embeddings = &mut model.recurrent.as_mut().unwrap().embeddings;
        embeddings[2..4].copy_from_slice(&[0.7, -0.4]);
        embeddings[4..6].copy_from_slice(&[-0.3, 0.8]);
        model.coefficients.copy_from_slice(&[0.3, -0.25, 0.2, 0.1]);
        model
    }

    fn composed_test_model(kinds: Vec<RunnableMixerKind>) -> SeededContextModel {
        let seed = 0x5eed_c0de;
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: kinds,
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,

            adapter_order: Vec::new(),
        };
        SeededContextModel {
            seed,
            rank: 2,
            context_length: 3,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![100_000.0, -80_000.0, 60_000.0, 40_000.0],
            bias: vec![0.1, -0.15, 0.05],
            ttt_e2e: false,
            recurrent: Some(initialize_recurrent_mixer_with_composition(
                seed, 3, &config,
            )),
            media_projectors: None,
            tokenizer: None,
        }
    }

    fn moslora_test_model() -> SeededContextModel {
        let mut model = recurrent_test_model();
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: Some(MosLoraConfig { rank: 2, alpha: 4 }),
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,

            adapter_order: Vec::new(),
        };
        model.coefficients.fill(0.35);
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            model.seed,
            model.vocabulary.len(),
            &config,
        ));
        for embedding in model
            .recurrent
            .as_mut()
            .unwrap()
            .embeddings
            .chunks_exact_mut(config.embedding_dim)
        {
            embedding.copy_from_slice(&[0.31, -0.27, 0.52]);
        }
        model
    }

    fn sulora_test_model() -> SeededContextModel {
        let mut model = recurrent_test_model();
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: Some(SuLoraConfig {
                rank: 2,
                expert_count: 4,
                alpha: 4,
            }),
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: vec![PostStackAdapterKind::SuLora],
        };
        model.coefficients.fill(0.35);
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            model.seed,
            model.vocabulary.len(),
            &config,
        ));
        for embedding in model
            .recurrent
            .as_mut()
            .unwrap()
            .embeddings
            .chunks_exact_mut(config.embedding_dim)
        {
            embedding.copy_from_slice(&[0.31, -0.27, 0.52]);
        }
        model
    }

    fn write_test_png(path: &Path, image: image::RgbImage) {
        let mut encoded = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut encoded, image::ImageFormat::Png)
            .unwrap();
        std::fs::write(path, encoded.into_inner()).unwrap();
    }

    fn write_test_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(b"RIFF").unwrap();
        file.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
        file.write_all(b"WAVEfmt ").unwrap();
        file.write_all(&16_u32.to_le_bytes()).unwrap();
        file.write_all(&1_u16.to_le_bytes()).unwrap();
        file.write_all(&1_u16.to_le_bytes()).unwrap();
        file.write_all(&sample_rate.to_le_bytes()).unwrap();
        file.write_all(&(sample_rate * 2).to_le_bytes()).unwrap();
        file.write_all(&2_u16.to_le_bytes()).unwrap();
        file.write_all(&16_u16.to_le_bytes()).unwrap();
        file.write_all(b"data").unwrap();
        file.write_all(&data_bytes.to_le_bytes()).unwrap();
        for sample in samples {
            file.write_all(&sample.to_le_bytes()).unwrap();
        }
    }

    fn write_test_video(path: &Path) {
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=5:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:sample_rate=16000:duration=1",
                "-shortest",
                "-c:v",
                "mpeg4",
                "-q:v",
                "5",
                "-c:a",
                "pcm_s16le",
                "-y",
            ])
            .arg(path)
            .status()
            .expect("FFmpeg is required for the local video conditioning test");
        assert!(status.success());
    }

    #[test]
    fn text_only_generation_remains_deterministic_and_bounded() {
        let model = recurrent_test_model();
        let first = generate_text(&model, "question text", 24, 0.8, 123).unwrap();
        let second = generate_text(&model, "question text", 24, 0.8, 123).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.chars().count(), 24);
    }

    #[test]
    fn empty_prompt_generation_starts_from_zero_recurrent_state() {
        for model in [
            recurrent_test_model(),
            compact_tanh_test_model(),
            moslora_test_model(),
            sulora_test_model(),
        ] {
            let first = generate_text(&model, "", 12, 0.8, 0x1234).unwrap();
            let reference =
                generate_text_internal(&model, "", "", 12, 0.8, 0x1234, None, false).unwrap();
            assert_eq!(first, reference);
            assert_eq!(first.chars().count(), 12);
        }
    }

    #[test]
    fn incremental_tanh_generation_matches_full_recomputation_through_window_rollover() {
        for model in [
            recurrent_test_model(),
            compact_tanh_test_model(),
            stacked_tanh_test_model(TanhRnnProjectionMode::Dense),
            stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
                residual_rank: 1,
            }),
        ] {
            assert!(supports_incremental_tanh_rnn_generation(&model));
            let optimized =
                generate_text_internal(&model, "ab", "ab", 18, 0.8, 0x1234, None, true).unwrap();
            let reference =
                generate_text_internal(&model, "ab", "ab", 18, 0.8, 0x1234, None, false).unwrap();
            assert_eq!(
                optimized, reference,
                "incremental state and full-window inference must sample the same output"
            );
            if model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights
                > 0
            {
                let on_demand = generate_text_with_on_demand_tanh_rnn_projections(
                    &model, "ab", 18, 0.8, 0x1234,
                )
                .unwrap();
                assert_eq!(
                    optimized, on_demand,
                    "on-demand reconstruction should preserve cached generation through context rollover"
                );
            }
        }
        let mut ttt_model = recurrent_test_model();
        ttt_model.ttt_e2e = true;
        assert!(!supports_incremental_tanh_rnn_generation(&ttt_model));
        assert!(!supports_incremental_tanh_rnn_generation(
            &moslora_test_model()
        ));
    }

    #[test]
    fn on_demand_tanh_generation_matches_cached_with_nonzero_residuals() {
        let mut compact = compact_tanh_test_model();
        let projection = compact
            .recurrent
            .as_mut()
            .unwrap()
            .seeded_tanh_projection
            .as_mut()
            .unwrap();
        projection.input_right.fill(0.02);
        projection.recurrent_right.fill(-0.015);
        validate_model(&compact).unwrap();

        let cached = generate_text(&compact, "ab", 18, 0.8, 0x9876).unwrap();
        let on_demand =
            generate_text_with_on_demand_tanh_rnn_projections(&compact, "ab", 18, 0.8, 0x9876)
                .unwrap();
        assert_eq!(cached, on_demand);
        assert_eq!(on_demand.chars().count(), 18);

        let cache_payload_bytes = compact
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;
        assert_eq!(
            cache_payload_bytes,
            RecurrentTanhRnnInferenceCache::from_model(&compact)
                .unwrap()
                .f32_payload_bytes(),
            "budget routing must estimate the exact f32 projection-cache payload"
        );
        let cached_by_budget = generate_text_with_tanh_rnn_projection_cache_budget(
            &compact,
            "ab",
            18,
            0.8,
            0x9876,
            cache_payload_bytes,
        )
        .unwrap();
        assert_eq!(cached_by_budget.text, cached);
        assert_eq!(
            cached_by_budget.strategy,
            TanhRnnProjectionGenerationStrategy::Cached
        );
        assert_eq!(
            cached_by_budget.estimated_cached_projection_f32_bytes,
            cache_payload_bytes
        );
        assert_eq!(
            cached_by_budget.projection_cache_budget_bytes,
            cache_payload_bytes
        );
        assert_eq!(
            cached_by_budget.selected_projection_cache_f32_bytes,
            cache_payload_bytes
        );
        assert_eq!(cached_by_budget.cached_projection_layers, 1);
        assert_eq!(cached_by_budget.cached_projection_layer_indices, vec![0]);
        assert_eq!(
            cached_by_budget.estimated_projection_reconstruction_work_units_per_step,
            cached_by_budget.estimated_projection_reconstruction_work_units_avoided_per_step
        );
        let cached_long = generate_text_with_tanh_rnn_projection_cache_budget(
            &compact,
            "ab",
            MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS + 1,
            0.8,
            0x9876,
            cache_payload_bytes,
        )
        .unwrap();
        assert_eq!(
            cached_long.strategy,
            TanhRnnProjectionGenerationStrategy::Cached
        );
        assert_eq!(
            cached_long.text.chars().count(),
            MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS + 1
        );
        let on_demand_budget_bytes = cache_payload_bytes.saturating_sub(1);
        let on_demand_by_budget = generate_text_with_tanh_rnn_projection_cache_budget(
            &compact,
            "ab",
            18,
            0.8,
            0x9876,
            on_demand_budget_bytes,
        )
        .unwrap();
        assert_eq!(on_demand_by_budget.text, cached);
        assert_eq!(
            on_demand_by_budget.strategy,
            TanhRnnProjectionGenerationStrategy::OnDemand
        );
        assert_eq!(
            on_demand_by_budget.estimated_cached_projection_f32_bytes,
            cache_payload_bytes
        );
        assert_eq!(
            on_demand_by_budget.projection_cache_budget_bytes,
            on_demand_budget_bytes
        );
        assert_eq!(on_demand_by_budget.selected_projection_cache_f32_bytes, 0);
        assert_eq!(on_demand_by_budget.cached_projection_layers, 0);
        assert!(on_demand_by_budget
            .cached_projection_layer_indices
            .is_empty());
        assert!(on_demand_by_budget.estimated_projection_reconstruction_work_units_per_step > 0);
        assert_eq!(
            on_demand_by_budget.estimated_projection_reconstruction_work_units_avoided_per_step,
            0
        );

        let stacked = stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
            residual_rank: 1,
        });
        validate_model(&stacked).unwrap();
        let stacked_mixer = stacked.recurrent.as_ref().unwrap();
        let first_layer_cache_bytes = stacked_mixer
            .hidden_dim
            .saturating_mul(stacked_mixer.embedding_dim)
            .saturating_add(
                stacked_mixer
                    .hidden_dim
                    .saturating_mul(stacked_mixer.hidden_dim),
            )
            .saturating_mul(std::mem::size_of::<f32>());
        let stacked_full_cache_bytes = stacked
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;
        assert!(first_layer_cache_bytes < stacked_full_cache_bytes);
        let stacked_cached = generate_text(&stacked, "abcdef", 18, 0.8, 0x9876).unwrap();
        let partially_cached = generate_text_with_tanh_rnn_projection_cache_budget(
            &stacked,
            "abcdef",
            18,
            0.8,
            0x9876,
            first_layer_cache_bytes,
        )
        .unwrap();
        assert_eq!(partially_cached.text, stacked_cached);
        assert_eq!(
            partially_cached.strategy,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
        );
        assert_eq!(
            partially_cached.selected_projection_cache_f32_bytes,
            first_layer_cache_bytes
        );
        assert_eq!(partially_cached.cached_projection_layers, 1);
        assert_eq!(partially_cached.cached_projection_layer_indices, vec![0]);
        assert_eq!(
            partially_cached.estimated_projection_reconstruction_work_units_per_step,
            stacked_full_cache_bytes / std::mem::size_of::<f32>() * 2
        );
        assert_eq!(
            partially_cached.estimated_projection_reconstruction_work_units_avoided_per_step,
            first_layer_cache_bytes / std::mem::size_of::<f32>() * 2
        );

        let second_layer_cache_bytes = stacked_mixer
            .hidden_dim
            .saturating_mul(stacked_mixer.hidden_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        assert!(first_layer_cache_bytes < second_layer_cache_bytes);
        let prioritized_partial = generate_text_with_tanh_rnn_projection_cache_budget(
            &stacked,
            "abcdef",
            18,
            0.8,
            0x9876,
            second_layer_cache_bytes,
        )
        .unwrap();
        assert_eq!(prioritized_partial.text, stacked_cached);
        assert_eq!(
            prioritized_partial.strategy,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
        );
        assert_eq!(
            prioritized_partial.selected_projection_cache_f32_bytes,
            second_layer_cache_bytes
        );
        assert_eq!(prioritized_partial.cached_projection_layers, 1);
        assert_eq!(prioritized_partial.cached_projection_layer_indices, vec![1]);
        assert_eq!(
            prioritized_partial.estimated_projection_reconstruction_work_units_avoided_per_step,
            second_layer_cache_bytes / std::mem::size_of::<f32>() * 2
        );

        assert!(generate_text_with_tanh_rnn_projection_cache_budget(
            &compact,
            "ab",
            MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS + 1,
            0.8,
            0x9876,
            on_demand_budget_bytes,
        )
        .unwrap_err()
        .contains("capped at 512"));

        let cached_full_prompt = generate_text(&compact, "abcd", 18, 0.8, 0x9876).unwrap();
        let on_demand_full_prompt =
            generate_text_with_on_demand_tanh_rnn_projections(&compact, "abcd", 18, 0.8, 0x9876)
                .unwrap();
        assert_eq!(cached_full_prompt, on_demand_full_prompt);
        assert!(generate_text_with_on_demand_tanh_rnn_projections(
            &recurrent_test_model(),
            "ab",
            18,
            0.8,
            0x9876
        )
        .is_err());
        assert!(generate_text_with_tanh_rnn_projection_cache_budget(
            &recurrent_test_model(),
            "ab",
            18,
            0.8,
            0x9876,
            0,
        )
        .is_err());

        let mut ttt_compact = compact.clone();
        ttt_compact.ttt_e2e = true;
        assert!(generate_text_with_on_demand_tanh_rnn_projections(
            &ttt_compact,
            "ab",
            18,
            0.8,
            0x9876
        )
        .is_err());
        assert!(generate_text_with_tanh_rnn_projection_cache_budget(
            &ttt_compact,
            "ab",
            18,
            0.8,
            0x9876,
            0,
        )
        .is_err());
        assert!(generate_text_with_on_demand_tanh_rnn_projections(
            &compact,
            "ab",
            MAX_ON_DEMAND_TANH_RNN_GENERATION_CHARACTERS + 1,
            0.8,
            0x9876
        )
        .is_err());
    }

    #[test]
    fn cache_budget_break_even_includes_planning_and_requires_slower_reuse() {
        assert_eq!(
            estimate_full_cache_build_break_even_contexts(10.0, 1.0, 2.0, 10.0, 20.0, 5.0),
            Some(3.5),
            "budget planning and selected-cache construction both count toward setup"
        );
        assert_eq!(
            estimate_full_cache_build_break_even_contexts(10.0, 1.0, 2.0, 10.0, 5.0, 5.0),
            None,
            "faster budgeted inference has no full-cache payback threshold"
        );
        assert_eq!(
            estimate_full_cache_build_break_even_contexts(10.0, 7.0, 4.0, 10.0, 20.0, 5.0),
            None,
            "planning and partial-cache setup can consume the full-cache build saving"
        );
        assert_eq!(
            estimate_full_cache_build_break_even_contexts(2.0, 1.0, 2.0, 10.0, 20.0, 5.0),
            None,
            "the full cache did not require extra construction time"
        );
        assert_eq!(
            estimate_full_cache_build_break_even_contexts(10.0, 1.0, 2.0, 10.0, 20.0, 0.0),
            None
        );
    }

    #[test]
    fn projection_cache_budget_benchmark_reports_partial_tradeoff() {
        let model = stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
            residual_rank: 1,
        });
        let mixer = model.recurrent.as_ref().unwrap();
        let additional_layer_cache_bytes = mixer
            .hidden_dim
            .saturating_mul(mixer.hidden_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        let benchmark =
            benchmark_tanh_rnn_projection_cache_budget(&model, additional_layer_cache_bytes, 1)
                .unwrap()
                .expect("compact all-tanh-RNN stack should be eligible");
        assert_eq!(
            benchmark.strategy,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
        );
        assert_eq!(
            benchmark.projection_cache_budget_bytes,
            additional_layer_cache_bytes
        );
        assert_eq!(
            benchmark.selected_projection_cache_f32_bytes,
            additional_layer_cache_bytes
        );
        assert_eq!(benchmark.cached_projection_layer_indices, vec![1]);
        assert_eq!(benchmark.maximum_probability_difference, 0.0);
        assert_eq!(
            benchmark.estimated_projection_reconstruction_work_units_avoided_per_step,
            additional_layer_cache_bytes / std::mem::size_of::<f32>() * 2
        );
        assert!(benchmark.budget_plan_milliseconds.is_finite());
        assert!(benchmark.budget_plan_milliseconds >= 0.0);
        assert!(benchmark.full_cache_build_milliseconds >= 0.0);
        assert!(benchmark.budgeted_cache_build_milliseconds >= 0.0);
        assert!(benchmark.full_cache_contexts_per_second.is_finite());
        assert!(benchmark.budgeted_contexts_per_second.is_finite());
        assert!(benchmark.recurrent_state_f32_bytes > 0);
        let capped =
            benchmark_tanh_rnn_projection_cache_budget(&model, additional_layer_cache_bytes, 10)
                .unwrap()
                .unwrap();
        assert_eq!(capped.iterations, 8);

        let on_demand = benchmark_tanh_rnn_projection_cache_budget(&model, 0, 1)
            .unwrap()
            .unwrap();
        assert_eq!(
            on_demand.strategy,
            TanhRnnProjectionGenerationStrategy::OnDemand
        );
        assert!(on_demand.cached_projection_layer_indices.is_empty());
        assert_eq!(on_demand.budgeted_cache_build_milliseconds, 0.0);
        assert!(on_demand.budget_plan_milliseconds.is_finite());
        assert_eq!(
            on_demand.estimated_projection_reconstruction_work_units_avoided_per_step,
            0
        );
        assert_eq!(on_demand.maximum_probability_difference, 0.0);
        assert!(benchmark_tanh_rnn_projection_cache_budget(&model, 0, 0).is_err());
        assert!(
            benchmark_tanh_rnn_projection_cache_budget(&recurrent_test_model(), 0, 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn projection_cache_budget_estimate_matches_runtime_selection() {
        let model = stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
            residual_rank: 1,
        });
        let mixer = model.recurrent.as_ref().unwrap();
        let additional_layer_cache_bytes = mixer
            .hidden_dim
            .saturating_mul(mixer.hidden_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        let estimate =
            estimate_tanh_rnn_projection_cache_budget(&model, additional_layer_cache_bytes)
                .unwrap()
                .expect("compact all-tanh-RNN stack should have a cache estimate");
        assert_eq!(
            estimate.strategy,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
        );
        assert_eq!(estimate.cached_projection_layer_indices, vec![1]);
        assert_eq!(
            estimate.selected_projection_cache_f32_bytes,
            additional_layer_cache_bytes
        );
        assert_eq!(
            estimate.estimated_projection_reconstruction_work_units_avoided_per_step,
            additional_layer_cache_bytes / std::mem::size_of::<f32>() * 2
        );

        let runtime = generate_text_with_tanh_rnn_projection_cache_budget(
            &model,
            "ab",
            1,
            0.8,
            0x9876,
            additional_layer_cache_bytes,
        )
        .unwrap();
        assert_eq!(runtime.strategy, estimate.strategy);
        assert_eq!(
            runtime.selected_projection_cache_f32_bytes,
            estimate.selected_projection_cache_f32_bytes
        );
        assert_eq!(
            runtime.cached_projection_layer_indices,
            estimate.cached_projection_layer_indices
        );
        assert_eq!(
            runtime.estimated_projection_reconstruction_work_units_avoided_per_step,
            estimate.estimated_projection_reconstruction_work_units_avoided_per_step
        );

        let on_demand = estimate_tanh_rnn_projection_cache_budget(&model, 0)
            .unwrap()
            .unwrap();
        assert_eq!(
            on_demand.strategy,
            TanhRnnProjectionGenerationStrategy::OnDemand
        );
        assert!(on_demand.cached_projection_layer_indices.is_empty());
        let full_budget = model
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;
        let full = estimate_tanh_rnn_projection_cache_budget(&model, full_budget)
            .unwrap()
            .unwrap();
        assert_eq!(full.strategy, TanhRnnProjectionGenerationStrategy::Cached);
        assert_eq!(full.selected_projection_cache_f32_bytes, full_budget);
        assert_eq!(full.cached_projection_layers, 2);
        assert!(
            estimate_tanh_rnn_projection_cache_budget(&recurrent_test_model(), 0)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn batched_budgeted_next_token_prediction_matches_single_requests() {
        let tokenizer = BpeTokenizer::train("ababababxyxy", 12, 1).unwrap();
        let mut model = initialize_token_model(
            0x5eed_ba7c,
            3,
            tokenizer,
            TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
        );
        let mut architecture =
            RecurrentCompositionConfig::from(RecurrentArchitectureConfig::default());
        architecture.mixer_kinds.push(RunnableMixerKind::TanhRnn);
        model.recurrent = Some(
            initialize_recurrent_mixer_with_composition_and_projection_mode(
                model.seed,
                model.vocabulary.len(),
                &architecture,
                TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
            ),
        );
        validate_model(&model).unwrap();
        let contexts = ["abab", "xyab", "ba"];
        let mixer = model.recurrent.as_ref().unwrap();
        let partial_budget_bytes = mixer
            .hidden_dim
            .saturating_mul(mixer.hidden_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        let full_cache_bytes = model
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;

        for budget_bytes in [0, partial_budget_bytes, full_cache_bytes] {
            let expected_strategy = if budget_bytes == 0 {
                TanhRnnProjectionGenerationStrategy::OnDemand
            } else if budget_bytes < full_cache_bytes {
                TanhRnnProjectionGenerationStrategy::PartiallyCached
            } else {
                TanhRnnProjectionGenerationStrategy::Cached
            };
            let batch = predict_next_tokens_with_tanh_rnn_projection_cache_budget(
                &model,
                &contexts,
                5,
                budget_bytes,
            )
            .unwrap();
            assert_eq!(batch.len(), contexts.len());
            assert!(batch
                .iter()
                .all(|prediction| prediction.strategy == expected_strategy));
            for (context, batched_prediction) in contexts.iter().zip(batch) {
                let single_prediction = predict_next_token_with_tanh_rnn_projection_cache_budget(
                    &model,
                    context,
                    5,
                    budget_bytes,
                )
                .unwrap();
                assert_eq!(batched_prediction, single_prediction);
            }
        }

        assert!(predict_next_tokens_with_tanh_rnn_projection_cache_budget(
            &model,
            &[],
            5,
            full_cache_bytes,
        )
        .unwrap()
        .is_empty());
        let oversized_batch = vec![""; MAX_TANH_RNN_BUDGETED_PREDICTION_BATCH + 1];
        assert!(predict_next_tokens_with_tanh_rnn_projection_cache_budget(
            &model,
            &oversized_batch,
            5,
            full_cache_bytes,
        )
        .unwrap_err()
        .contains("limited to 64 contexts"));
        assert!(predict_next_tokens_with_tanh_rnn_projection_cache_budget(
            &recurrent_test_model(),
            &contexts,
            5,
            0,
        )
        .is_err());
        let mut ttt_model = model.clone();
        ttt_model.ttt_e2e = true;
        assert!(predict_next_tokens_with_tanh_rnn_projection_cache_budget(
            &ttt_model, &contexts, 5, 0,
        )
        .unwrap_err()
        .contains("without TTT"));
    }

    #[test]
    fn projection_cache_budget_sweep_reports_monotone_work_savings() {
        let model = stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
            residual_rank: 1,
        });
        let sweep = benchmark_tanh_rnn_projection_cache_budget_sweep(&model, 1)
            .unwrap()
            .expect("compact all-tanh-RNN stack should support the bounded sweep");
        assert_eq!(sweep.iterations, 1);
        assert_eq!(sweep.points.len(), 5);
        let full_cache_bytes = model
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;
        let expected_percentages = [0, 25, 50, 75, 100];
        let mut previous_work_avoided = 0;
        for (point, expected_percent) in sweep.points.iter().zip(expected_percentages) {
            assert_eq!(point.budget_percent, expected_percent);
            let benchmark = &point.benchmark;
            assert_eq!(benchmark.iterations, 1);
            assert_eq!(
                benchmark.projection_cache_budget_bytes,
                full_cache_bytes.saturating_mul(expected_percent) / 100
            );
            assert!(
                benchmark.selected_projection_cache_f32_bytes
                    <= benchmark.projection_cache_budget_bytes
            );
            assert!(benchmark.budget_plan_milliseconds.is_finite());
            assert!(benchmark.budget_plan_milliseconds >= 0.0);
            assert!(
                benchmark.estimated_projection_reconstruction_work_units_avoided_per_step
                    >= previous_work_avoided
            );
            assert_eq!(benchmark.maximum_probability_difference, 0.0);
            previous_work_avoided =
                benchmark.estimated_projection_reconstruction_work_units_avoided_per_step;
        }
        assert_eq!(
            sweep.points[0].benchmark.strategy,
            TanhRnnProjectionGenerationStrategy::OnDemand
        );
        assert_eq!(
            sweep.points[0].benchmark.budgeted_cache_build_milliseconds,
            0.0
        );
        assert_eq!(
            sweep.points[4].benchmark.strategy,
            TanhRnnProjectionGenerationStrategy::Cached
        );
        let shared_full_cache_build = sweep.points[0].benchmark.full_cache_build_milliseconds;
        assert!(sweep
            .points
            .iter()
            .all(|point| point.benchmark.full_cache_build_milliseconds == shared_full_cache_build));
        assert_eq!(
            sweep.points[4].benchmark.budgeted_cache_build_milliseconds,
            shared_full_cache_build
        );
        assert_eq!(
            sweep.points[4]
                .benchmark
                .selected_projection_cache_f32_bytes,
            full_cache_bytes
        );
        assert!(benchmark_tanh_rnn_projection_cache_budget_sweep(&model, 0).is_err());
        assert!(benchmark_tanh_rnn_projection_cache_budget_sweep(&model, 9).is_err());
        assert!(
            benchmark_tanh_rnn_projection_cache_budget_sweep(&recurrent_test_model(), 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn projection_cache_budget_ties_prefer_the_smaller_payload() {
        let mut model = stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
            residual_rank: 1,
        });
        let (
            primary_seed,
            primary_input_dim,
            primary_hidden_dim,
            additional_seed,
            additional_input_dim,
            additional_hidden_dim,
        ) = {
            let mixer = model.recurrent.as_ref().unwrap();
            (
                mixer.seeded_tanh_projection.as_ref().unwrap().seed,
                mixer.embedding_dim,
                mixer.hidden_dim,
                mixer.additional_layers[0]
                    .seeded_tanh_projection
                    .as_ref()
                    .unwrap()
                    .seed,
                mixer.additional_layers[0].input_dim,
                mixer.additional_layers[0].hidden_dim,
            )
        };
        let primary_projection = initialize_seeded_tanh_rnn_projection(
            primary_seed,
            primary_input_dim,
            primary_hidden_dim,
            3,
        );
        let additional_projection = initialize_seeded_tanh_rnn_projection(
            additional_seed,
            additional_input_dim,
            additional_hidden_dim,
            2,
        );
        let mixer = model.recurrent.as_mut().unwrap();
        mixer.seeded_tanh_projection = Some(primary_projection);
        mixer.additional_layers[0].seeded_tanh_projection = Some(additional_projection);
        validate_model(&model).unwrap();

        let primary_weight_count = primary_hidden_dim
            .saturating_mul(primary_input_dim)
            .saturating_add(primary_hidden_dim.saturating_mul(primary_hidden_dim));
        let additional_weight_count = additional_hidden_dim
            .saturating_mul(additional_input_dim)
            .saturating_add(additional_hidden_dim.saturating_mul(additional_hidden_dim));
        let primary_payload_bytes = primary_weight_count.saturating_mul(std::mem::size_of::<f32>());
        let additional_payload_bytes =
            additional_weight_count.saturating_mul(std::mem::size_of::<f32>());
        assert_eq!(
            primary_weight_count.saturating_mul(4),
            additional_weight_count.saturating_mul(3),
            "the selected projections should tie on the rank-weighted reconstruction estimate"
        );
        assert!(primary_payload_bytes < additional_payload_bytes);
        assert!(
            primary_payload_bytes.saturating_add(additional_payload_bytes)
                > additional_payload_bytes
        );

        let cache = RecurrentTanhRnnInferenceCache::from_model_with_payload_budget(
            &model,
            additional_payload_bytes,
        )
        .unwrap();
        assert!(cache.layer(0).is_some());
        assert!(cache.layer(1).is_none());
        assert_eq!(cache.f32_payload_bytes(), primary_payload_bytes);
    }

    #[test]
    fn moslora_trains_a_w_b_and_changes_inference_after_zero_b_initialization() {
        let mut model = moslora_test_model();
        let initial = model.clone();
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
            target: 0,
        };
        let mut without_adapter = model.clone();
        without_adapter.recurrent.as_mut().unwrap().moslora_adapter = None;
        without_adapter
            .recurrent
            .as_mut()
            .unwrap()
            .adapter_order
            .clear();
        assert_eq!(
            recurrent_forward(&model, &example).logits,
            recurrent_forward(&without_adapter, &example).logits,
            "zero B must make the initial MoSLoRA residual exactly zero"
        );
        let initial_adapter = initial
            .recurrent
            .as_ref()
            .unwrap()
            .moslora_adapter
            .as_ref()
            .unwrap();
        assert!(initial_adapter
            .output_factors
            .iter()
            .all(|value| *value == 0.0));
        let expected_parameter_delta = initial_adapter.parameter_count();
        assert_eq!(
            model.parameter_count() - without_adapter.parameter_count(),
            expected_parameter_delta
        );

        for target in [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0] {
            let mut example = example.clone();
            example.target = target;
            train_recurrent_one(&mut model, &example, 0.04);
        }
        let trained = model
            .recurrent
            .as_ref()
            .unwrap()
            .moslora_adapter
            .as_ref()
            .unwrap();
        assert_ne!(trained.input_factors, initial_adapter.input_factors);
        assert_ne!(trained.mixer, initial_adapter.mixer);
        assert_ne!(trained.output_factors, initial_adapter.output_factors);
        assert_ne!(
            recurrent_forward(&model, &example).logits,
            recurrent_forward(&without_adapter, &example).logits,
            "the trained post-stack adapter must participate in inference"
        );
        assert!(model.architecture_label().contains("MoSLoRA A-W-B"));
        validate_model(&model).unwrap();
    }

    #[test]
    fn sulora_trains_subspaces_and_router_and_changes_inference_without_training_its_basis() {
        let mut model = sulora_test_model();
        let initial = model.clone();
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
            target: 0,
        };
        let mut without_adapter = model.clone();
        without_adapter.recurrent.as_mut().unwrap().sulora_adapter = None;
        without_adapter
            .recurrent
            .as_mut()
            .unwrap()
            .adapter_order
            .clear();
        assert_eq!(
            recurrent_forward(&model, &example).logits,
            recurrent_forward(&without_adapter, &example).logits,
            "zero output subspaces must make the initial SuLoRA residual exactly zero"
        );
        let initial_adapter = initial
            .recurrent
            .as_ref()
            .unwrap()
            .sulora_adapter
            .as_ref()
            .unwrap();
        assert!(initial_adapter.subspaces.iter().all(|value| *value == 0.0));
        assert_eq!(
            model.parameter_count() - without_adapter.parameter_count(),
            initial_adapter.trainable_parameter_count(),
            "the frozen input basis must not count as a trainable parameter"
        );

        for target in [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0] {
            let mut example = example.clone();
            example.target = target;
            train_recurrent_one(&mut model, &example, 0.04);
        }
        let trained = model
            .recurrent
            .as_ref()
            .unwrap()
            .sulora_adapter
            .as_ref()
            .unwrap();
        assert_ne!(trained.subspaces, initial_adapter.subspaces);
        assert_ne!(trained.router, initial_adapter.router);
        assert_eq!(trained.input_basis, initial_adapter.input_basis);
        assert_ne!(
            recurrent_forward(&model, &example).logits,
            recurrent_forward(&without_adapter, &example).logits,
            "the trained adapter must participate in normal inference"
        );
        assert!(model.architecture_label().contains("SuLoRA"));
        validate_model(&model).unwrap();
    }

    #[test]
    fn inline_sulora_residual_is_consumed_by_later_recurrent_blocks() {
        let seed = 0x5eed_c0de;
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn, RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: Some(SuLoraConfig {
                rank: 1,
                expert_count: 2,
                alpha: 2,
            }),
            sulora_stack_position: Some(1),
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: vec![PostStackAdapterKind::SuLora],
        };
        let mut model = recurrent_test_model();
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            seed,
            model.vocabulary.len(),
            &config,
        ));
        let mixer = model.recurrent.as_mut().unwrap();
        mixer.input_weights.fill(0.0);
        mixer.recurrent_weights.fill(0.0);
        mixer.hidden_bias.fill(0.0);
        for layer in &mut mixer.additional_layers {
            layer.input_weights.fill(0.0);
            layer.recurrent_weights.fill(0.0);
            layer.hidden_bias.fill(0.0);
        }
        let adapter = mixer.sulora_adapter.as_mut().unwrap();
        adapter.input_basis.fill(1.0);
        adapter.subspaces.fill(1.0);
        adapter.router.fill(0.0);

        let inputs = vec![vec![0.5, 0.5, 0.5], vec![-0.2, 0.3, 0.7]];
        let (states, layer_caches, stack_cache) = mixer_forward_sequence(mixer, &inputs);
        let stack_cache = stack_cache.expect("in-stack SuLoRA forward cache");
        assert_eq!(stack_cache.after_layer_count, 1);
        assert_eq!(layer_caches.len(), 2);
        assert_eq!(layer_caches[1].inputs, states[1..]);

        let mut without_sulora = mixer.clone();
        without_sulora.sulora_adapter = None;
        without_sulora.sulora_stack_position = None;
        without_sulora.adapter_order.clear();
        let (_, baseline_caches, baseline_stack_cache) =
            mixer_forward_sequence(&without_sulora, &inputs);
        assert!(baseline_stack_cache.is_none());
        assert_eq!(baseline_caches[1].inputs, inputs);
        assert_ne!(
            layer_caches[1].inputs, baseline_caches[1].inputs,
            "the later recurrence block must receive the SuLoRA-modified sequence"
        );
    }

    #[test]
    fn inline_sulora_bptt_matches_finite_differences_before_and_after_its_boundary() {
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn, RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: Some(SuLoraConfig {
                rank: 1,
                expert_count: 2,
                alpha: 2,
            }),
            sulora_stack_position: Some(1),
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: vec![PostStackAdapterKind::SuLora],
        };
        let mut model = recurrent_test_model();
        model.ttt_e2e = false;
        model.coefficients.fill(0.19);
        model.bias.fill(0.0);
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            model.seed,
            model.vocabulary.len(),
            &config,
        ));
        {
            let mixer = model.recurrent.as_mut().unwrap();
            for embedding in mixer.embeddings.chunks_exact_mut(config.embedding_dim) {
                embedding.copy_from_slice(&[0.25, -0.17, 0.31]);
            }
            mixer.input_weights.fill(0.14);
            mixer.recurrent_weights.fill(0.04);
            mixer.hidden_bias.fill(-0.03);
            for layer in &mut mixer.additional_layers {
                layer.input_weights.fill(0.11);
                layer.recurrent_weights.fill(0.02);
                layer.hidden_bias.fill(-0.01);
            }
            let sulora = mixer.sulora_adapter.as_mut().unwrap();
            sulora.subspaces.fill(0.35);
            sulora.router.fill(0.02);
        }
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], model.context_length, 2, 3),
            target: 2,
        };
        let loss = |candidate: &SeededContextModel| {
            recurrent_cross_entropy_loss(candidate, &example, None)
        };
        let step = |candidate: &mut SeededContextModel, index: usize, delta: f32| {
            candidate.recurrent.as_mut().unwrap().input_weights[index] += delta;
        };
        let numeric_gradient = |index: usize| {
            let mut plus = model.clone();
            let mut minus = model.clone();
            step(&mut plus, index, 1.0e-3);
            step(&mut minus, index, -1.0e-3);
            (loss(&plus) - loss(&minus)) / 2.0e-3
        };
        let mut updated = model.clone();
        let learning_rate = 1.0e-4;
        train_recurrent_one_raw(&mut updated, &example, learning_rate, None);
        let analytical_upstream = (model.recurrent.as_ref().unwrap().input_weights[0]
            - updated.recurrent.as_ref().unwrap().input_weights[0])
            / learning_rate;
        let numerical_upstream = numeric_gradient(0);
        assert!(
            (analytical_upstream - numerical_upstream).abs() < 0.02,
            "BPTT gradient before the SuLoRA boundary: {analytical_upstream} should match {numerical_upstream}"
        );

        let sulora_index = 0;
        let mut plus = model.clone();
        let mut minus = model.clone();
        plus.recurrent
            .as_mut()
            .unwrap()
            .sulora_adapter
            .as_mut()
            .unwrap()
            .subspaces[sulora_index] += 1.0e-3;
        minus
            .recurrent
            .as_mut()
            .unwrap()
            .sulora_adapter
            .as_mut()
            .unwrap()
            .subspaces[sulora_index] -= 1.0e-3;
        let numerical_sulora = (loss(&plus) - loss(&minus)) / 2.0e-3;
        let analytical_sulora = (model
            .recurrent
            .as_ref()
            .unwrap()
            .sulora_adapter
            .as_ref()
            .unwrap()
            .subspaces[sulora_index]
            - updated
                .recurrent
                .as_ref()
                .unwrap()
                .sulora_adapter
                .as_ref()
                .unwrap()
                .subspaces[sulora_index])
            / learning_rate;
        assert!(
            (analytical_sulora - numerical_sulora).abs() < 0.02,
            "SuLoRA BPTT gradient: {analytical_sulora} should match {numerical_sulora}"
        );
    }

    #[test]
    fn ttt_adaptation_is_prompt_local_causal_and_ephemeral() {
        let mut model = recurrent_test_model();
        model.ttt_e2e = true;
        let original = model.clone();
        let prefix_adaptation = ttt_adapt_model_for_context(&model, &[1, 2], None);
        let longer_adaptation = ttt_adapt_model_for_context(&model, &[1, 2, 1], None);
        assert_ne!(
            trainable_parameter_vector(&prefix_adaptation),
            trainable_parameter_vector(&model),
            "inner adaptation must update continuous model parameters beyond an ephemeral bias"
        );
        assert_ne!(
            trainable_parameter_vector(&longer_adaptation),
            trainable_parameter_vector(&prefix_adaptation),
            "later observed prompt pairs may contribute additional updates"
        );
        assert_eq!(model, original, "inference adaptation must not persist");

        let query = RecurrentExample {
            context_ids: vec![1, 2],
            context_bucket: context_bucket(&[1, 2], 3, 2, 3),
            target: 0,
        };
        let support = ttt_support_examples(&model, &query.context_ids);
        assert_eq!(support.len(), 1);
        assert_eq!(support[0].context_ids, vec![1]);
        assert_eq!(support[0].target, 2);
        assert_ne!(support[0].target, query.target);
        assert_eq!(
            ttt_adapt_model_for_context(&model, &query.context_ids, None),
            ttt_adapt_model_for_context(&model, &query.context_ids, None),
            "prompt-only adaptation cannot depend on the held-out query label"
        );

        let adapted_probabilities = recurrent_probabilities(&model, &[1, 2, 1]);
        let mut no_ttt_model = model.clone();
        no_ttt_model.ttt_e2e = false;
        let baseline_probabilities = recurrent_probabilities(&no_ttt_model, &[1, 2, 1]);
        assert_eq!(
            baseline_probabilities,
            recurrent_base_probabilities(&no_ttt_model, &[1, 2, 1]),
            "inference without TTT should use base weights directly without cloning/adapting"
        );
        assert_ne!(adapted_probabilities, baseline_probabilities);
        assert!(adapted_probabilities
            .iter()
            .all(|probability| probability.is_finite()));

        let mut meta_trained_model = original.clone();
        train_recurrent_one(&mut meta_trained_model, &query, 0.01);
        assert_ne!(meta_trained_model.bias, original.bias);
        assert_ne!(meta_trained_model.coefficients, original.coefficients);
        assert_eq!(model, original, "training uses independent model state");
    }

    #[test]
    fn ttt_inner_loop_updates_the_composed_procedural_stack_and_adapter() {
        let seed = 0x5eed_c0de;
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![
                RunnableMixerKind::TanhRnn,
                RunnableMixerKind::LivConvolution,
                RunnableMixerKind::StateMatrix,
                RunnableMixerKind::TttE2eHiddenState,
                RunnableMixerKind::GatedDeltaNet,
            ],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: Some(SeededAdapterConfig {
                rank: 1,
                seed_count: 1,
            }),
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,

            adapter_order: Vec::new(),
        };
        let mut model = recurrent_test_model();
        model.ttt_e2e = true;
        model.coefficients.fill(0.12);
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            seed,
            model.vocabulary.len(),
            &config,
        ));
        let recurrent = model.recurrent.as_mut().unwrap();
        for embedding in recurrent.embeddings.chunks_exact_mut(config.embedding_dim) {
            embedding.copy_from_slice(&[0.3, -0.4, 0.6]);
        }
        for parameter in &mut recurrent
            .additional_layers
            .last_mut()
            .unwrap()
            .gated_delta
            .as_mut()
            .unwrap()
            .qkv_projection
        {
            *parameter *= 8.0;
        }
        let adapted = ttt_adapt_model_for_context(&model, &[1, 2], None);
        let before = model.recurrent.as_ref().unwrap();
        let after = adapted.recurrent.as_ref().unwrap();

        assert_ne!(adapted.bias, model.bias);
        assert_ne!(adapted.coefficients, model.coefficients);
        assert_ne!(after.embeddings, before.embeddings);
        assert_ne!(after.input_weights, before.input_weights);
        assert_ne!(
            after.additional_layers[0]
                .liv
                .as_ref()
                .unwrap()
                .input_projection,
            before.additional_layers[0]
                .liv
                .as_ref()
                .unwrap()
                .input_projection
        );
        assert_ne!(
            after.additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qkv_projection,
            before.additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qkv_projection
        );
        assert_ne!(
            after.additional_layers[1]
                .state_matrix
                .as_ref()
                .unwrap()
                .key_projection,
            before.additional_layers[1]
                .state_matrix
                .as_ref()
                .unwrap()
                .key_projection
        );
        assert_ne!(
            after.additional_layers[2]
                .ttt_hidden_state
                .as_ref()
                .unwrap()
                .qkv_projection,
            before.additional_layers[2]
                .ttt_hidden_state
                .as_ref()
                .unwrap()
                .qkv_projection
        );
        assert_ne!(
            after.adapter.as_ref().unwrap().output_factors,
            before.adapter.as_ref().unwrap().output_factors
        );
        assert_eq!(
            trainable_parameter_vector(&model).len(),
            model.parameter_count(),
            "the meta-parameter vector includes all continuous checkpointed tensors"
        );
    }

    #[test]
    fn ttt_inner_loop_updates_rosa_adapter_parameters() {
        let config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: true,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,

            adapter_order: Vec::new(),
        };
        let mut model = recurrent_test_model();
        model.ttt_e2e = true;
        model.coefficients.fill(0.12);
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            0x5eed_705a,
            model.vocabulary.len(),
            &config,
        ));
        let original = model.clone();
        let adapted = ttt_adapt_model_for_context(&model, &[1, 2, 1], None);
        let before = original
            .recurrent
            .as_ref()
            .unwrap()
            .rosa_adapter
            .as_ref()
            .unwrap();
        let after = adapted
            .recurrent
            .as_ref()
            .unwrap()
            .rosa_adapter
            .as_ref()
            .unwrap();
        assert_ne!(after.embedding_zero, before.embedding_zero);
        assert_ne!(after.embedding_one, before.embedding_one);
        assert_eq!(model, original, "prompt adaptation must remain ephemeral");
        assert_eq!(
            trainable_parameter_vector(&adapted).len(),
            adapted.parameter_count(),
            "ROSA parameters are included in the continuous meta-parameter vector"
        );
    }

    #[test]
    fn ttt_outer_update_matches_the_unrolled_causal_sequence_objective() {
        let mut model = recurrent_test_model();
        model.ttt_e2e = true;
        let query = RecurrentExample {
            context_ids: vec![1, 2, 1, 2],
            context_bucket: context_bucket(&[1, 2, 1, 2], 3, 2, 3),
            target: 0,
        };
        let support = ttt_support_examples(&model, &query.context_ids);
        assert_eq!(
            support.len(),
            3,
            "the episode must contain multiple causal updates"
        );
        let parameters = trainable_parameter_vector(&model);
        let parameter_indices = [
            query.context_bucket * model.rank,
            model.coefficients.len(),
            model.coefficients.len() + model.bias.len(),
            model.coefficients.len()
                + model.bias.len()
                + model.recurrent.as_ref().unwrap().embeddings.len(),
        ];
        let objective = |initial: &SeededContextModel| {
            let mut current = initial.clone();
            current.ttt_e2e = false;
            let mut total_loss = 0.0;
            for support_example in &support {
                total_loss += recurrent_cross_entropy_loss(&current, support_example, None);
                inner_update_all_parameters(
                    &mut current,
                    support_example,
                    None,
                    crate::ttt_e2e::INNER_LEARNING_RATE,
                );
            }
            total_loss += recurrent_cross_entropy_loss(&current, &query, None);
            total_loss / (support.len() + 1) as f32
        };
        for parameter_index in parameter_indices {
            let mut meta_trained = model.clone();
            train_recurrent_ttt_episode(&mut meta_trained, &query, 1.0, None);
            let meta_gradient = parameters[parameter_index]
                - trainable_parameter_vector(&meta_trained)[parameter_index];

            let mut plus = model.clone();
            let mut minus = model.clone();
            let mut plus_parameters = parameters.clone();
            let mut minus_parameters = parameters.clone();
            plus_parameters[parameter_index] += 1.0e-3;
            minus_parameters[parameter_index] -= 1.0e-3;
            assert!(set_trainable_parameter_vector(&mut plus, &plus_parameters));
            assert!(set_trainable_parameter_vector(
                &mut minus,
                &minus_parameters
            ));
            let numeric = (objective(&plus) - objective(&minus)) / 2.0e-3;
            assert!(meta_gradient.is_finite());
            assert!(
                (meta_gradient - numeric).abs() < 0.04,
                "unrolled sequence meta-gradient at parameter {parameter_index}: {meta_gradient} should track direct finite difference {numeric}"
            );
        }
    }

    #[test]
    fn ttt_chimera_starter_matches_full_parameter_and_causal_meta_gradients() {
        let mut draft = crate::architecture::ArchitectureDraft::chimera_starter();
        draft
            .layers
            .iter_mut()
            .find(|layer| layer.kind == crate::architecture::LayerKind::LivConvolution)
            .unwrap()
            .liv_convolution_width = 5;
        let runnable = draft
            .runnable_architecture()
            .expect("the GUI starter remains runnable");
        let config = RecurrentCompositionConfig::from(&runnable);
        assert_eq!(config.sulora_stack_position, Some(3));
        assert_eq!(
            config.liv_convolution_widths,
            vec![None, Some(5), None, None, None, None, None, None]
        );
        let mut model = recurrent_test_model();
        model.rank = config.readout_rank;
        model.coefficients.fill(0.19);
        model.ttt_e2e = true;
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            model.seed,
            model.vocabulary.len(),
            &config,
        ));
        {
            let mixer = model.recurrent.as_mut().unwrap();
            for embedding in mixer.embeddings.chunks_exact_mut(config.embedding_dim) {
                embedding.copy_from_slice(&[0.28, -0.36]);
            }
            let rosa = mixer.additional_layers[2].rosa.as_mut().unwrap();
            rosa.embedding_zero.fill(0.04);
            rosa.embedding_one.fill(-0.03);
            let sulora = mixer.sulora_adapter.as_mut().unwrap();
            for (index, value) in sulora.subspaces.iter_mut().enumerate() {
                *value = 0.03 + index as f32 * 0.007;
            }
            for (index, value) in sulora.router.iter_mut().enumerate() {
                *value = -0.02 + index as f32 * 0.005;
            }
        }
        let query = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], model.context_length, 2, 3),
            target: 2,
        };
        let support = ttt_support_examples(&model, &query.context_ids);
        assert_eq!(
            support.len(),
            2,
            "the starter episode uses two causal updates"
        );
        let mixer = model.recurrent.as_ref().unwrap();
        assert_eq!(mixer.additional_layers.len(), 7);
        assert_eq!(mixer.adapter_order, config.adapter_order);
        assert!(
            mixer.additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qk_l2_normalization
        );
        assert_eq!(
            mixer.additional_layers[0]
                .liv
                .as_ref()
                .unwrap()
                .convolution_width,
            5
        );

        let parameters = trainable_parameter_vector(&model);
        assert_eq!(parameters.len(), model.parameter_count());
        let gradients = crate::ttt_e2e::recurrent_loss_gradient(&model, &query, None);
        assert_eq!(gradients.len(), parameters.len());
        let first_layer = RecurrentMixerLayer {
            mixer_kind: mixer.mixer_kind,
            input_dim: mixer.embedding_dim,
            hidden_dim: mixer.hidden_dim,
            input_weights: mixer.input_weights.clone(),
            recurrent_weights: mixer.recurrent_weights.clone(),
            seeded_tanh_projection: mixer.seeded_tanh_projection.clone(),
            hidden_bias: mixer.hidden_bias.clone(),
            liv: mixer.liv.clone(),
            gated_delta: mixer.gated_delta.clone(),
            state_matrix: mixer.state_matrix.clone(),
            ttt_hidden_state: mixer.ttt_hidden_state.clone(),
            rosa: mixer.rosa.clone(),
            jepa: mixer.jepa.clone(),
            jepa_ema: mixer.jepa_ema.clone(),
            titans: mixer.titans.clone(),
            rma: mixer.rma.clone(),
        };
        let layers = std::iter::once(first_layer)
            .chain(mixer.additional_layers.iter().cloned())
            .collect::<Vec<_>>();
        let mut cursor = model.coefficients.len() + model.bias.len() + mixer.embeddings.len();
        let hidden_state_layer_index = 2;
        let hidden_state = layers[hidden_state_layer_index]
            .ttt_hidden_state
            .as_ref()
            .expect("starter includes TTT-E2E Hidden State");
        let hidden_rate_index = cursor
            + layers[..hidden_state_layer_index]
                .iter()
                .map(RecurrentMixerLayer::parameter_count)
                .sum::<usize>()
            + hidden_state.parameter_count()
            - 1;
        assert!((parameters[hidden_rate_index] - hidden_state.inner_learning_rate).abs() < 1.0e-8);
        let mut rate_test_model = model.clone();
        {
            let hidden = rate_test_model
                .recurrent
                .as_mut()
                .unwrap()
                .additional_layers[1]
                .ttt_hidden_state
                .as_mut()
                .unwrap();
            hidden.qkv_projection.fill(0.0);
            for projection in 0..3 {
                for row in 0..hidden.hidden_dim {
                    let start =
                        projection * hidden.hidden_dim * hidden.input_dim + row * hidden.input_dim;
                    let (first, second) = if row % 2 == 0 {
                        (0.9, -0.8)
                    } else {
                        (-0.7, 0.6)
                    };
                    hidden.qkv_projection[start] = first;
                    hidden.qkv_projection[start + 1] = second;
                }
            }
            hidden.qkv_bias.fill(0.1);
            hidden.decay_projection.fill(0.05);
            hidden.decay_bias.fill(0.0);
            hidden.update_projection.fill(0.0);
            hidden.update_bias = 0.8;
            for (index, value) in hidden.initial_state.iter_mut().enumerate() {
                *value = ((index as f32 * 0.31).sin() + 0.2) * 0.25;
            }
        }
        let rate_parameters = trainable_parameter_vector(&rate_test_model);
        let rate_gradients =
            crate::ttt_e2e::recurrent_loss_gradient(&rate_test_model, &query, None);
        assert_eq!(rate_parameters.len(), parameters.len());
        assert!(
            (rate_parameters[hidden_rate_index] - hidden_state.inner_learning_rate).abs() < 1.0e-8
        );
        let rate_epsilon = 1.0e-3;
        let mut plus_rate = rate_parameters.clone();
        let mut minus_rate = rate_parameters.clone();
        plus_rate[hidden_rate_index] += rate_epsilon;
        minus_rate[hidden_rate_index] -= rate_epsilon;
        let mut plus_rate_model = rate_test_model.clone();
        let mut minus_rate_model = rate_test_model.clone();
        assert!(set_trainable_parameter_vector(
            &mut plus_rate_model,
            &plus_rate
        ));
        assert!(set_trainable_parameter_vector(
            &mut minus_rate_model,
            &minus_rate
        ));
        let numeric_rate_gradient = (recurrent_cross_entropy_loss(&plus_rate_model, &query, None)
            - recurrent_cross_entropy_loss(&minus_rate_model, &query, None))
            / (2.0 * rate_epsilon);
        assert!(rate_gradients[hidden_rate_index].abs() > 1.0e-9);
        assert!(
            (rate_gradients[hidden_rate_index] - numeric_rate_gradient).abs() < 0.01,
            "Hidden State rate gradient {} should track finite difference {numeric_rate_gradient} (parameter index {hidden_rate_index})",
            rate_gradients[hidden_rate_index]
        );
        let mut rate_direction = vec![0.0; rate_parameters.len()];
        rate_direction[hidden_rate_index] = 1.0;
        let (_, rate_hvp) = crate::ttt_e2e::recurrent_loss_gradient_hvp(
            &rate_test_model,
            &query,
            None,
            &rate_direction,
        );
        let plus_rate_gradient =
            crate::ttt_e2e::recurrent_loss_gradient(&plus_rate_model, &query, None);
        let minus_rate_gradient =
            crate::ttt_e2e::recurrent_loss_gradient(&minus_rate_model, &query, None);
        let numeric_rate_hvp = (plus_rate_gradient[hidden_rate_index]
            - minus_rate_gradient[hidden_rate_index])
            / (2.0 * rate_epsilon);
        assert!(
            (rate_hvp[hidden_rate_index] - numeric_rate_hvp).abs() < 0.02,
            "Hidden State rate HVP {} should track finite difference {numeric_rate_hvp}",
            rate_hvp[hidden_rate_index]
        );
        for (index, layer) in layers.iter().enumerate() {
            let end = cursor + layer.parameter_count();
            assert!(
                gradients[cursor..end]
                    .iter()
                    .any(|gradient| gradient.abs() > 1.0e-9),
                "configured recurrence layer {index} must receive an inner-loop gradient"
            );
            if let Some(rosa) = layer.rosa.as_ref() {
                let rosa_start = end - rosa.parameter_count();
                assert!(gradients[rosa_start..end]
                    .iter()
                    .any(|gradient| gradient.abs() > 1.0e-9),
                    "ROSA embeddings must receive a meta-gradient through the following Gated DeltaNet block"
                );
            }
            cursor = end;
        }
        let sulora = mixer.sulora_adapter.as_ref().unwrap();
        let sulora_end = cursor + sulora.subspaces.len() + sulora.router.len();
        assert!(gradients[cursor..sulora_end]
            .iter()
            .any(|gradient| gradient.abs() > 1.0e-9));
        cursor = sulora_end;
        assert_eq!(
            cursor,
            gradients.len(),
            "the gradient trace covers the full starter parameter vector"
        );

        let direction = (0..parameters.len())
            .map(|index| ((index as f32 * 0.37).sin() + (index as f32 * 0.11).cos()) * 0.5)
            .collect::<Vec<_>>();
        let directional_gradient = gradients
            .iter()
            .zip(&direction)
            .map(|(gradient, direction)| gradient * direction)
            .sum::<f32>();
        let loss_at_offset = |offset: f32| {
            let mut candidate = model.clone();
            let shifted = parameters
                .iter()
                .zip(&direction)
                .map(|(parameter, direction)| parameter + offset * direction)
                .collect::<Vec<_>>();
            assert!(set_trainable_parameter_vector(&mut candidate, &shifted));
            recurrent_cross_entropy_loss(&candidate, &query, None)
        };
        let epsilon = 1.0e-4;
        let numeric_gradient =
            (loss_at_offset(epsilon) - loss_at_offset(-epsilon)) / (2.0 * epsilon);
        assert!(
            (directional_gradient - numeric_gradient).abs() < 0.01,
            "starter-stack directional gradient {directional_gradient} should track finite difference {numeric_gradient}"
        );

        let objective = |initial: &SeededContextModel| {
            let mut current = initial.clone();
            current.ttt_e2e = false;
            let mut total_loss = 0.0;
            for example in &support {
                total_loss += recurrent_cross_entropy_loss(&current, example, None);
                inner_update_all_parameters(
                    &mut current,
                    example,
                    None,
                    crate::ttt_e2e::INNER_LEARNING_RATE,
                );
            }
            total_loss += recurrent_cross_entropy_loss(&current, &query, None);
            total_loss / (support.len() + 1) as f32
        };
        let objective_at_offset = |offset: f32| {
            let mut candidate = model.clone();
            let shifted = parameters
                .iter()
                .zip(&direction)
                .map(|(parameter, direction)| parameter + offset * direction)
                .collect::<Vec<_>>();
            assert!(set_trainable_parameter_vector(&mut candidate, &shifted));
            objective(&candidate)
        };
        let numeric_meta_gradient =
            (objective_at_offset(epsilon) - objective_at_offset(-epsilon)) / (2.0 * epsilon);
        let mut meta_trained = model.clone();
        train_recurrent_ttt_episode(&mut meta_trained, &query, 1.0, None);
        let meta_parameters = trainable_parameter_vector(&meta_trained);
        let observed_meta_gradient = parameters
            .iter()
            .zip(&meta_parameters)
            .zip(&direction)
            .map(|((initial, updated), direction)| (*initial - *updated) * *direction)
            .sum::<f32>();
        assert!(
            (observed_meta_gradient - numeric_meta_gradient).abs() < 0.03,
            "full-starter causal meta-gradient {observed_meta_gradient} should track unrolled finite difference {numeric_meta_gradient}"
        );
        let rate_objective_at_offset = |offset: f32| {
            let mut candidate = rate_test_model.clone();
            let mut shifted = rate_parameters.clone();
            shifted[hidden_rate_index] += offset;
            assert!(set_trainable_parameter_vector(&mut candidate, &shifted));
            objective(&candidate)
        };
        let numeric_rate_meta_gradient = (rate_objective_at_offset(rate_epsilon)
            - rate_objective_at_offset(-rate_epsilon))
            / (2.0 * rate_epsilon);
        let mut rate_meta_trained = rate_test_model.clone();
        train_recurrent_ttt_episode(&mut rate_meta_trained, &query, 1.0, None);
        let rate_meta_parameters = trainable_parameter_vector(&rate_meta_trained);
        let observed_rate_meta_gradient =
            rate_parameters[hidden_rate_index] - rate_meta_parameters[hidden_rate_index];
        assert!(
            (observed_rate_meta_gradient - numeric_rate_meta_gradient).abs() < 0.05,
            "full-starter Hidden State rate meta-gradient {observed_rate_meta_gradient} should track unrolled finite difference {numeric_rate_meta_gradient}"
        );
        let support_adapted =
            ttt_adapt_model_for_context(&rate_test_model, &query.context_ids, None);
        let support_mixer = support_adapted.recurrent.as_ref().unwrap();
        let support_rate = support_mixer.additional_layers[1]
            .ttt_hidden_state
            .as_ref()
            .unwrap()
            .inner_learning_rate;
        assert_ne!(support_rate, hidden_state.inner_learning_rate);
        assert!(
            (crate::architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
                ..=crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0)
                .contains(&support_rate)
        );
        assert_ne!(
            support_mixer.additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qkv_projection,
            rate_test_model
                .recurrent
                .as_ref()
                .unwrap()
                .additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qkv_projection
        );
        assert!(
            meta_trained.ttt_e2e,
            "outer training preserves the checkpointed TTT mode"
        );

        let mut bptt_model = model.clone();
        bptt_model.ttt_e2e = false;
        let before_bptt = trainable_parameter_vector(&bptt_model);
        train_recurrent_one_raw(&mut bptt_model, &query, 0.1, None);
        let after_bptt = trainable_parameter_vector(&bptt_model);
        let mut bptt_cursor = model.coefficients.len() + model.bias.len() + mixer.embeddings.len();
        for (index, layer) in layers.iter().enumerate() {
            let end = bptt_cursor + layer.parameter_count();
            assert!(
                before_bptt[bptt_cursor..end]
                    .iter()
                    .zip(&after_bptt[bptt_cursor..end])
                    .any(|(before, after)| before != after),
                "full-starter BPTT must update recurrence layer {index}"
            );
            if let Some(rosa) = layer.rosa.as_ref() {
                let rosa_start = end - rosa.parameter_count();
                assert!(
                    before_bptt[rosa_start..end]
                        .iter()
                        .zip(&after_bptt[rosa_start..end])
                        .any(|(before, after)| before != after),
                    "full-starter BPTT must update the ordered ROSA recurrence embeddings"
                );
            }
            bptt_cursor = end;
        }
        assert!(
            before_bptt[bptt_cursor..]
                .iter()
                .zip(&after_bptt[bptt_cursor..])
                .any(|(before, after)| before != after),
            "full-starter BPTT must update SuLoRA parameters"
        );

        let checkpoint = temporary_path("chimera-ordered-sulora-v27.json");
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["sulora_stack_position"], 3);
        assert_eq!(
            payload["recurrent"]["additional_layers"][2]["mixer_kind"],
            "rosa_recurrence"
        );
        assert!(
            payload["recurrent"]["additional_layers"][2]["rosa_recurrence"]["embedding_zero"]
                .is_array()
        );
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), model);
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn moslora_ttt_updates_all_factors_and_matches_outer_and_unrolled_gradients() {
        let mut model = moslora_test_model();
        model.ttt_e2e = true;
        model
            .recurrent
            .as_mut()
            .unwrap()
            .moslora_adapter
            .as_mut()
            .unwrap()
            .output_factors
            .copy_from_slice(&[0.2, -0.3, 0.15, -0.11, 0.19, 0.27]);
        let query = RecurrentExample {
            context_ids: vec![1, 2, 1, 2],
            context_bucket: context_bucket(&[1, 2, 1, 2], 3, 2, 3),
            target: 0,
        };
        let original_adapter = model
            .recurrent
            .as_ref()
            .unwrap()
            .moslora_adapter
            .as_ref()
            .unwrap()
            .clone();
        let adapted = ttt_adapt_model_for_context(&model, &query.context_ids, None);
        let adapted_adapter = adapted
            .recurrent
            .as_ref()
            .unwrap()
            .moslora_adapter
            .as_ref()
            .unwrap();
        assert_ne!(
            adapted_adapter.input_factors,
            original_adapter.input_factors
        );
        assert_ne!(adapted_adapter.mixer, original_adapter.mixer);
        assert_ne!(
            adapted_adapter.output_factors,
            original_adapter.output_factors
        );
        assert_eq!(
            trainable_parameter_vector(&model).len(),
            model.parameter_count(),
            "MoSLoRA A/W/B must all be in TTT's trainable vector"
        );

        let mut without_moslora = model.clone();
        without_moslora.recurrent.as_mut().unwrap().moslora_adapter = None;
        let start = trainable_parameter_vector(&without_moslora).len();
        let parameters = trainable_parameter_vector(&model);
        let gradients = crate::ttt_e2e::recurrent_loss_gradient(&model, &query, None);
        let groups = [
            start..start + original_adapter.input_factors.len(),
            start + original_adapter.input_factors.len()
                ..start + original_adapter.input_factors.len() + original_adapter.mixer.len(),
            start + original_adapter.input_factors.len() + original_adapter.mixer.len()
                ..parameters.len(),
        ];
        let selected = groups.map(|range| {
            range
                .max_by(|left, right| gradients[*left].abs().total_cmp(&gradients[*right].abs()))
                .unwrap()
        });
        let epsilon = 1.0e-3;
        for parameter_index in selected {
            assert!(gradients[parameter_index].abs() > 1e-7);
            let mut plus = model.clone();
            let mut minus = model.clone();
            let mut plus_parameters = parameters.clone();
            let mut minus_parameters = parameters.clone();
            plus_parameters[parameter_index] += epsilon;
            minus_parameters[parameter_index] -= epsilon;
            assert!(set_trainable_parameter_vector(&mut plus, &plus_parameters));
            assert!(set_trainable_parameter_vector(
                &mut minus,
                &minus_parameters
            ));
            let numeric = (recurrent_cross_entropy_loss(&plus, &query, None)
                - recurrent_cross_entropy_loss(&minus, &query, None))
                / (2.0 * epsilon);
            assert!(
                (gradients[parameter_index] - numeric).abs() < 2.0e-3,
                "MoSLoRA outer gradient at {parameter_index}: {} vs {numeric}",
                gradients[parameter_index]
            );
        }

        let support = ttt_support_examples(&model, &query.context_ids);
        let objective = |initial: &SeededContextModel| {
            let mut current = initial.clone();
            current.ttt_e2e = false;
            let mut total = 0.0;
            for example in &support {
                total += recurrent_cross_entropy_loss(&current, example, None);
                inner_update_all_parameters(
                    &mut current,
                    example,
                    None,
                    crate::ttt_e2e::INNER_LEARNING_RATE,
                );
            }
            (total + recurrent_cross_entropy_loss(&current, &query, None))
                / (support.len() + 1) as f32
        };
        for parameter_index in selected {
            let mut meta_trained = model.clone();
            train_recurrent_ttt_episode(&mut meta_trained, &query, 1.0, None);
            let meta_gradient = parameters[parameter_index]
                - trainable_parameter_vector(&meta_trained)[parameter_index];
            let mut plus = model.clone();
            let mut minus = model.clone();
            let mut plus_parameters = parameters.clone();
            let mut minus_parameters = parameters.clone();
            plus_parameters[parameter_index] += epsilon;
            minus_parameters[parameter_index] -= epsilon;
            assert!(set_trainable_parameter_vector(&mut plus, &plus_parameters));
            assert!(set_trainable_parameter_vector(
                &mut minus,
                &minus_parameters
            ));
            let numeric = (objective(&plus) - objective(&minus)) / (2.0 * epsilon);
            assert!(meta_gradient.is_finite());
            assert!(
                (meta_gradient - numeric).abs() < 0.05,
                "MoSLoRA unrolled meta-gradient at {parameter_index}: {meta_gradient} vs {numeric}"
            );
        }
    }

    #[test]
    fn sulora_ttt_updates_trainable_adapter_tensors_and_matches_outer_gradients() {
        let mut model = sulora_test_model();
        model.ttt_e2e = true;
        model
            .recurrent
            .as_mut()
            .unwrap()
            .sulora_adapter
            .as_mut()
            .unwrap()
            .subspaces
            .copy_from_slice(&[
                0.12, -0.20, 0.07, -0.13, 0.11, 0.18, 0.09, 0.16, -0.14, 0.20, -0.08, 0.10,
            ]);
        let query = RecurrentExample {
            context_ids: vec![1, 2, 1, 2],
            context_bucket: context_bucket(&[1, 2, 1, 2], 3, 2, 3),
            target: 0,
        };
        let original_adapter = model
            .recurrent
            .as_ref()
            .unwrap()
            .sulora_adapter
            .as_ref()
            .unwrap()
            .clone();
        let adapted = ttt_adapt_model_for_context(&model, &query.context_ids, None);
        let adapted_adapter = adapted
            .recurrent
            .as_ref()
            .unwrap()
            .sulora_adapter
            .as_ref()
            .unwrap();
        assert_ne!(adapted_adapter.subspaces, original_adapter.subspaces);
        assert_ne!(adapted_adapter.router, original_adapter.router);
        assert_eq!(adapted_adapter.input_basis, original_adapter.input_basis);
        assert_eq!(
            trainable_parameter_vector(&model).len(),
            model.parameter_count(),
            "the frozen SuLoRA basis must be excluded from TTT's trainable vector"
        );

        let mut without_sulora = model.clone();
        without_sulora.recurrent.as_mut().unwrap().sulora_adapter = None;
        without_sulora
            .recurrent
            .as_mut()
            .unwrap()
            .adapter_order
            .clear();
        let start = trainable_parameter_vector(&without_sulora).len();
        let parameters = trainable_parameter_vector(&model);
        let gradients = crate::ttt_e2e::recurrent_loss_gradient(&model, &query, None);
        let subspace_len = original_adapter.subspaces.len();
        let groups = [
            start..start + subspace_len,
            start + subspace_len..parameters.len(),
        ];
        let selected = groups.map(|range| {
            range
                .max_by(|left, right| gradients[*left].abs().total_cmp(&gradients[*right].abs()))
                .unwrap()
        });
        let epsilon = 1.0e-3;
        for parameter_index in selected {
            assert!(gradients[parameter_index].abs() > 1.0e-7);
            let mut plus = model.clone();
            let mut minus = model.clone();
            let mut plus_parameters = parameters.clone();
            let mut minus_parameters = parameters.clone();
            plus_parameters[parameter_index] += epsilon;
            minus_parameters[parameter_index] -= epsilon;
            assert!(set_trainable_parameter_vector(&mut plus, &plus_parameters));
            assert!(set_trainable_parameter_vector(
                &mut minus,
                &minus_parameters
            ));
            let numeric = (recurrent_cross_entropy_loss(&plus, &query, None)
                - recurrent_cross_entropy_loss(&minus, &query, None))
                / (2.0 * epsilon);
            assert!(
                (gradients[parameter_index] - numeric).abs() < 2.0e-3,
                "SuLoRA outer gradient at {parameter_index}: {} vs {numeric}",
                gradients[parameter_index]
            );
        }

        let mut meta_trained = model.clone();
        train_recurrent_ttt_episode(&mut meta_trained, &query, 1.0, None);
        let meta_adapter = meta_trained
            .recurrent
            .as_ref()
            .unwrap()
            .sulora_adapter
            .as_ref()
            .unwrap();
        assert_ne!(meta_adapter.subspaces, original_adapter.subspaces);
        assert_eq!(meta_adapter.input_basis, original_adapter.input_basis);
    }

    #[test]
    fn exact_model_hvps_match_centered_gradient_differences_across_mixer_families_and_adapters() {
        let query = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
            target: 0,
        };
        let mut composed = composed_test_model(vec![
            RunnableMixerKind::TanhRnn,
            RunnableMixerKind::LivConvolution,
            RunnableMixerKind::GatedDeltaNet,
            RunnableMixerKind::StateMatrix,
            RunnableMixerKind::TttE2eHiddenState,
        ]);
        composed.coefficients.fill(0.02);
        composed.bias.fill(0.01);
        composed.recurrent.as_mut().unwrap().adapter = Some(
            SeededLowRankAdapter::new(
                0x5eed_c0de,
                3,
                3,
                SeededAdapterConfig {
                    rank: 2,
                    seed_count: 2,
                },
            )
            .unwrap(),
        );
        let rosa_config = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: true,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,

            adapter_order: Vec::new(),
        };
        let rosa_model = SeededContextModel {
            seed: 0x5eed_c0de,
            rank: 2,
            context_length: 3,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![0.02; 4],
            bias: vec![0.01; 3],
            ttt_e2e: false,
            recurrent: Some(initialize_recurrent_mixer_with_composition(
                0x5eed_c0de,
                3,
                &rosa_config,
            )),
            media_projectors: None,
            tokenizer: None,
        };
        let cases = [
            ("ordered mixers + seeded low-rank adapter", composed, false),
            (
                "piecewise-constant ROSA route + learned embeddings",
                rosa_model,
                true,
            ),
        ];
        for (label, model, rosa_only_direction) in cases {
            let parameters = trainable_parameter_vector(&model);
            let mut direction = parameters
                .iter()
                .enumerate()
                .map(|(index, _)| if index % 2 == 0 { 0.07 } else { -0.05 })
                .collect::<Vec<_>>();
            if rosa_only_direction {
                direction.fill(0.0);
                let rosa = model
                    .recurrent
                    .as_ref()
                    .unwrap()
                    .rosa_adapter
                    .as_ref()
                    .unwrap();
                let rosa_start = parameters.len() - rosa.parameter_count();
                direction[rosa_start] = 0.2;
                direction[rosa_start + rosa.embedding_zero.len()] = -0.15;
            }
            let (exact_gradient, exact_hvp) =
                crate::ttt_e2e::recurrent_loss_gradient_hvp(&model, &query, None, &direction);
            let epsilon = 5.0e-3;
            let perturb_model = |sign: f32| {
                let mut perturbed = model.clone();
                let values = parameters
                    .iter()
                    .zip(&direction)
                    .map(|(&parameter, &tangent)| parameter + sign * epsilon * tangent)
                    .collect::<Vec<_>>();
                assert!(set_trainable_parameter_vector(&mut perturbed, &values));
                perturbed
            };
            let plus_model = perturb_model(1.0);
            let minus_model = perturb_model(-1.0);
            let plus = crate::ttt_e2e::recurrent_loss_gradient(&plus_model, &query, None);
            let minus = crate::ttt_e2e::recurrent_loss_gradient(&minus_model, &query, None);
            let mut max_error = 0.0f32;
            let mut max_reference = 0.0f32;
            let mut max_error_index = 0usize;
            let mut max_error_values = (0.0f32, 0.0f32);
            for (index, ((&exact, &plus_value), &minus_value)) in
                exact_hvp.iter().zip(&plus).zip(&minus).enumerate()
            {
                let numeric = (plus_value - minus_value) / (2.0 * epsilon);
                let error = (exact - numeric).abs();
                if error > max_error {
                    max_error = error;
                    max_error_index = index;
                    max_error_values = (exact, numeric);
                }
                max_reference = max_reference.max(exact.abs().max(numeric.abs()));
            }
            assert!(
                max_error < 0.015 + 0.04 * max_reference,
                "{label}: exact HVP differs from centered gradient-difference oracle by {max_error} at parameter {max_error_index} (exact {}, numeric {}, scale {max_reference})",
                max_error_values.0,
                max_error_values.1,
            );
            let numeric_directional_gradient =
                (recurrent_cross_entropy_loss(&plus_model, &query, None)
                    - recurrent_cross_entropy_loss(&minus_model, &query, None))
                    / (2.0 * epsilon);
            let exact_directional_gradient = exact_gradient
                .iter()
                .zip(&direction)
                .map(|(&gradient, &tangent)| gradient * tangent)
                .sum::<f32>();
            assert!(
                (exact_directional_gradient - numeric_directional_gradient).abs() < 0.02,
                "{label}: exact trace directional gradient {exact_directional_gradient} should match production-forward finite difference {numeric_directional_gradient}"
            );
        }
    }

    #[test]
    fn image_patches_and_user_text_change_the_same_recurrent_inference_path() {
        let red_path = temporary_path("image-red.png");
        let blue_path = temporary_path("image-blue.png");
        write_test_png(
            &red_path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([255, 0, 0])),
        );
        write_test_png(
            &blue_path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([0, 0, 255])),
        );
        let model = recurrent_test_model();
        let embedding_dim = model.recurrent.as_ref().unwrap().embedding_dim;
        let red = project_local_image(&red_path, model.seed, embedding_dim).unwrap();
        let blue = project_local_image(&blue_path, model.seed, embedding_dim).unwrap();
        assert_ne!(red, blue);
        let text_ids = context_ids_from_text(&model, "What is in the picture?");
        let red_probabilities = recurrent_probabilities_with_multimodal(&model, &text_ids, &red);
        let blue_probabilities = recurrent_probabilities_with_multimodal(&model, &text_ids, &blue);
        assert!(red_probabilities
            .iter()
            .zip(&blue_probabilities)
            .any(|(left, right)| (left - right).abs() > 1e-7));

        let generated = generate_text_with_image(
            &model,
            "bounded full assistant prompt",
            "What is in the picture?",
            &red_path,
            12,
            0.8,
            7,
        )
        .unwrap();
        assert_eq!(generated.chars().count(), 12);

        let red_input = project_local_image(&red_path, model.seed, embedding_dim).unwrap();
        let generated_generic = generate_text_with_multimodal_input(
            &model,
            "bounded full assistant prompt",
            "What is in the picture?",
            &red_input,
            12,
            0.8,
            7,
        )
        .unwrap();
        assert_eq!(generated_generic.chars().count(), 12);

        let liv_architecture = RecurrentArchitectureConfig {
            embedding_dim,
            hidden_dim: 8,
            readout_rank: model.rank,
            mixer_kind: RunnableMixerKind::LivConvolution,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let mut liv_model = model.clone();
        liv_model.recurrent = Some(initialize_recurrent_mixer_with_shape(
            model.seed,
            model.vocabulary.len(),
            liv_architecture,
        ));
        let liv_red = recurrent_probabilities_with_multimodal(&liv_model, &text_ids, &red);
        let liv_blue = recurrent_probabilities_with_multimodal(&liv_model, &text_ids, &blue);
        assert_eq!(liv_red.len(), model.vocabulary.len());
        assert_eq!(liv_blue.len(), model.vocabulary.len());
        let liv_mixer = liv_model.recurrent.as_ref().unwrap();
        let with_text = |media: &ProjectedMultimodalInput| {
            let embeddings = mixer_multimodal_inputs(
                liv_mixer,
                liv_model.media_projectors.as_ref(),
                &text_ids,
                media,
            );
            mixer_forward_sequence(liv_mixer, &embeddings)
                .0
                .last()
                .unwrap()
                .clone()
        };
        assert_ne!(with_text(&red), with_text(&blue));
        let liv_generated = generate_text_with_image(
            &liv_model,
            "bounded full assistant prompt",
            "What is in the picture?",
            &red_path,
            8,
            0.8,
            7,
        )
        .unwrap();
        assert_eq!(liv_generated.chars().count(), 8);

        let _ = std::fs::remove_file(red_path);
        let _ = std::fs::remove_file(blue_path);
    }

    #[test]
    fn image_generation_requires_the_procedural_recurrent_model_without_fallback() {
        let path = temporary_path("non-recurrent.png");
        write_test_png(
            &path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([32, 64, 96])),
        );
        let mut model = recurrent_test_model();
        model.recurrent = None;
        let result = generate_text_with_image(&model, "prompt", "text", &path, 8, 0.8, 0);
        let _ = std::fs::remove_file(path);
        assert!(result
            .unwrap_err()
            .contains("requires the trained recurrent model"));
    }

    #[test]
    fn decoded_local_audio_and_video_condition_the_same_recurrent_generation_path() {
        let audio_path = temporary_path("condition.wav");
        let audio_samples = (0..4_000)
            .map(|index| ((index as f32 * 0.03).sin() * 20_000.0) as i16)
            .collect::<Vec<_>>();
        write_test_wav(&audio_path, 8_000, &audio_samples);

        let video_path = temporary_path("condition.avi");
        write_test_video(&video_path);
        let model = recurrent_test_model();
        let audio_output = generate_text_with_audio(
            &model,
            "bounded audio prompt",
            "What is heard?",
            &audio_path,
            12,
            0.8,
            17,
        )
        .unwrap();
        let video_output = generate_text_with_video(
            &model,
            "bounded video prompt",
            "What happens?",
            &video_path,
            12,
            0.8,
            19,
        )
        .unwrap();
        let _ = std::fs::remove_file(audio_path);
        let _ = std::fs::remove_file(video_path);

        assert_eq!(audio_output.chars().count(), 12);
        assert_eq!(video_output.chars().count(), 12);
    }

    #[test]
    fn standard_and_seed_search_split_boundaries_are_distinct() {
        assert_eq!(
            split_boundaries(1_000, SplitPlan::StandardTrainValidation),
            (800, 1_000)
        );
        assert_eq!(
            split_boundaries(1_000, SplitPlan::SeedSearchThreeWay),
            (700, 850)
        );
        assert_eq!(
            split_boundaries(1_000, SplitPlan::SeedSearchThreeWayRecurrent),
            (700, 850)
        );
    }

    #[test]
    fn recurrent_bptt_updates_embeddings_and_weights_with_correct_recurrent_gradient_direction() {
        let mut model = recurrent_test_model();
        validate_model(&model).unwrap();
        let context_ids = vec![1, 2, 1];
        let example = RecurrentExample {
            context_bucket: context_bucket(&context_ids, 3, 2, 3),
            context_ids,
            target: 2,
        };
        let original = model.clone();
        let loss = |candidate: &SeededContextModel| {
            -recurrent_probabilities(candidate, &example.context_ids)[example.target].ln()
        };
        let epsilon = 1e-3;
        let (gradient_index, numeric_gradient) =
            (0..original.recurrent.as_ref().unwrap().recurrent_weights.len())
                .map(|index| {
                    let mut plus = original.clone();
                    let mut minus = original.clone();
                    plus.recurrent.as_mut().unwrap().recurrent_weights[index] += epsilon;
                    minus.recurrent.as_mut().unwrap().recurrent_weights[index] -= epsilon;
                    (index, (loss(&plus) - loss(&minus)) / (2.0 * epsilon))
                })
                .max_by(|left, right| left.1.abs().total_cmp(&right.1.abs()))
                .unwrap();
        assert!(numeric_gradient.abs() > 1e-5);

        let learning_rate = 1e-4;
        train_recurrent_one(&mut model, &example, learning_rate);
        let updated = model.recurrent.as_ref().unwrap();
        let original_mixer = original.recurrent.as_ref().unwrap();
        let recurrent_delta = updated.recurrent_weights[gradient_index]
            - original_mixer.recurrent_weights[gradient_index];
        assert!(recurrent_delta * numeric_gradient < 0.0);
        assert!((recurrent_delta + learning_rate * numeric_gradient).abs() < 1e-6);
        assert!(updated
            .embeddings
            .iter()
            .zip(&original_mixer.embeddings)
            .any(|(a, b)| a != b));
        assert!(updated
            .input_weights
            .iter()
            .zip(&original_mixer.input_weights)
            .any(|(a, b)| a != b));
        assert!(updated
            .recurrent_weights
            .iter()
            .zip(&original_mixer.recurrent_weights)
            .any(|(a, b)| a != b));
        assert!(model
            .coefficients
            .iter()
            .zip(&original.coefficients)
            .any(|(a, b)| a != b));
        assert!(model.bias.iter().zip(&original.bias).any(|(a, b)| a != b));
    }

    #[test]
    fn ordered_composition_changes_inference_and_backpropagates_through_each_supported_block() {
        let mut model = composed_test_model(vec![
            RunnableMixerKind::GatedDeltaNet,
            RunnableMixerKind::LivConvolution,
            RunnableMixerKind::TanhRnn,
        ]);
        let reversed = composed_test_model(vec![
            RunnableMixerKind::LivConvolution,
            RunnableMixerKind::TanhRnn,
            RunnableMixerKind::GatedDeltaNet,
        ]);
        validate_model(&model).unwrap();
        let context_ids = vec![1, 2, 1];
        let predictions = recurrent_probabilities(&model, &context_ids);
        assert!(predictions
            .iter()
            .all(|probability| probability.is_finite()));
        let forward = recurrent_forward(
            &model,
            &RecurrentExample {
                context_bucket: context_bucket(&context_ids, 3, 2, 3),
                context_ids: context_ids.clone(),
                target: 2,
            },
        );
        let reordered_forward = recurrent_forward(
            &reversed,
            &RecurrentExample {
                context_bucket: context_bucket(&context_ids, 3, 2, 3),
                context_ids: context_ids.clone(),
                target: 2,
            },
        );
        assert_eq!(forward.layer_caches.len(), 3);
        assert!(matches!(
            forward.layer_caches[0].cache,
            RecurrentLayerCache::GatedDelta(_)
        ));
        assert!(matches!(
            forward.layer_caches[1].cache,
            RecurrentLayerCache::Liv(_)
        ));
        assert!(matches!(
            forward.layer_caches[2].cache,
            RecurrentLayerCache::TanhRnn(None)
        ));
        assert!(forward.hidden_states[1]
            .iter()
            .zip(&reordered_forward.hidden_states[1])
            .any(|(left, right)| (left - right).abs() > 1e-7));
        let target = predictions
            .iter()
            .enumerate()
            .min_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .unwrap();
        let example = RecurrentExample {
            context_bucket: context_bucket(&context_ids, 3, 2, 3),
            context_ids: context_ids.clone(),
            target,
        };
        let original = model.clone();
        train_recurrent_one(&mut model, &example, 0.05);
        let updated = model.recurrent.as_ref().unwrap();
        let initial = original.recurrent.as_ref().unwrap();
        assert!(updated
            .gated_delta
            .as_ref()
            .unwrap()
            .qkv_projection
            .iter()
            .zip(&initial.gated_delta.as_ref().unwrap().qkv_projection)
            .any(|(after, before)| after != before));
        let liv_after = updated.additional_layers[0].liv.as_ref().unwrap();
        let liv_before = initial.additional_layers[0].liv.as_ref().unwrap();
        assert!(liv_after
            .input_projection
            .iter()
            .zip(&liv_before.input_projection)
            .any(|(after, before)| after != before));
        let tanh_after = &updated.additional_layers[1].input_weights;
        let tanh_before = &initial.additional_layers[1].input_weights;
        assert!(tanh_after
            .iter()
            .zip(tanh_before)
            .any(|(after, before)| after != before));
    }

    #[test]
    fn ttt_hidden_state_runs_trains_and_round_trips_in_a_cooperating_stack() {
        let seed = 0x1a7e_6a7e;
        let composition = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: 2,
            mixer_kinds: vec![
                RunnableMixerKind::TanhRnn,
                RunnableMixerKind::LivConvolution,
                RunnableMixerKind::TttE2eHiddenState,
                RunnableMixerKind::StateMatrix,
                RunnableMixerKind::GatedDeltaNet,
            ],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: Vec::new(),
        };
        let mut model = recurrent_test_model();
        model.seed = seed;
        model.ttt_e2e = true;
        model.coefficients.fill(0.04);
        model.bias.fill(0.01);
        model.recurrent = Some(initialize_recurrent_mixer_with_composition(
            seed,
            model.vocabulary.len(),
            &composition,
        ));
        let ids = vec![1, 2, 1];
        let example = RecurrentExample {
            context_bucket: context_bucket(
                &ids,
                model.context_length,
                model.context_buckets,
                model.vocabulary.len(),
            ),
            context_ids: ids.clone(),
            target: 0,
        };
        let forward = recurrent_forward(&model, &example);
        assert_eq!(forward.layer_caches.len(), 5);
        assert!(matches!(
            forward.layer_caches[2].cache,
            RecurrentLayerCache::TttHiddenState(_)
        ));
        let before_bptt = model.recurrent.as_ref().unwrap().additional_layers[1]
            .ttt_hidden_state
            .as_ref()
            .unwrap()
            .clone();
        train_recurrent_one_raw(&mut model, &example, 0.02, None);
        let trained = model.recurrent.as_ref().unwrap().additional_layers[1]
            .ttt_hidden_state
            .as_ref()
            .unwrap();
        assert_ne!(
            trained.qkv_projection, before_bptt.qkv_projection,
            "TTT Hidden State must receive ordinary BPTT updates"
        );
        let adapted = ttt_adapt_model_for_context(&model, &ids, None);
        let adapted_ttt = adapted.recurrent.as_ref().unwrap().additional_layers[1]
            .ttt_hidden_state
            .as_ref()
            .unwrap();
        assert_ne!(
            adapted_ttt.initial_state, trained.initial_state,
            "the separate bounded support/query method includes Hidden State parameters"
        );
        assert!(
            (crate::architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
                ..=crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0)
                .contains(&adapted_ttt.inner_learning_rate)
        );
        assert_ne!(
            adapted.recurrent.as_ref().unwrap().additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qkv_projection,
            model.recurrent.as_ref().unwrap().additional_layers[3]
                .gated_delta
                .as_ref()
                .unwrap()
                .qkv_projection,
            "the same full-stack support update must reach a downstream recurrence block"
        );
        let predictions = predict_next_character(&model, "abab", usize::MAX).unwrap();
        assert!(predictions
            .iter()
            .all(|(_, probability)| probability.is_finite()));
        let checkpoint = temporary_path("chimera-v30.json");
        let legacy_v27 = temporary_path("chimera-unrelated-migration-v27.json");
        let malformed_v28 = temporary_path("chimera-malformed-current-rate.json");
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert!(
            payload["recurrent"]["additional_layers"][1]["ttt_hidden_state"]
                ["learned_inner_learning_rate"]
                .is_number()
        );
        assert!(payload["recurrent"].get("rwkv7").is_none());
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, model);
        let mut old_payload = payload.clone();
        old_payload["version"] = json!(27);
        old_payload["recurrent"]["additional_layers"]
            .as_array_mut()
            .unwrap()
            .remove(2);
        let mut legacy_expected = model.clone();
        legacy_expected
            .recurrent
            .as_mut()
            .unwrap()
            .additional_layers
            .remove(2);
        for layer in old_payload["recurrent"]["additional_layers"]
            .as_array_mut()
            .unwrap()
        {
            if let Some(ttt) = layer
                .get_mut("ttt_hidden_state")
                .and_then(Value::as_object_mut)
            {
                ttt.remove("learned_inner_learning_rate");
            }
        }
        std::fs::write(&legacy_v27, serde_json::to_vec(&old_payload).unwrap()).unwrap();
        let legacy_mixer = legacy_expected.recurrent.as_mut().unwrap();
        if let Some(ttt) = &mut legacy_mixer.ttt_hidden_state {
            ttt.inner_learning_rate = ttt.config.inner_learning_rate_micros as f32 / 1_000_000.0;
        }
        for layer in &mut legacy_mixer.additional_layers {
            if let Some(ttt) = &mut layer.ttt_hidden_state {
                ttt.inner_learning_rate =
                    ttt.config.inner_learning_rate_micros as f32 / 1_000_000.0;
            }
        }
        assert_eq!(load_checkpoint(&legacy_v27).unwrap(), legacy_expected);

        old_payload["version"] = json!(28);
        let ttt = &mut old_payload["recurrent"]["additional_layers"][1]["ttt_hidden_state"];
        ttt["learned_inner_learning_rate"] = json!(0.5);
        std::fs::write(&malformed_v28, serde_json::to_vec(&old_payload).unwrap()).unwrap();
        assert!(load_checkpoint(&malformed_v28)
            .unwrap_err()
            .contains("out of range"));
        let mut missing_rate = payload;
        missing_rate["recurrent"]["additional_layers"][1]["ttt_hidden_state"]
            .as_object_mut()
            .unwrap()
            .remove("learned_inner_learning_rate");
        std::fs::write(&malformed_v28, serde_json::to_vec(&missing_rate).unwrap()).unwrap();
        assert!(load_checkpoint(&malformed_v28)
            .unwrap_err()
            .contains("learned rate"));
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(legacy_v27);
        let _ = std::fs::remove_file(malformed_v28);
    }

    #[test]
    fn gui_chimera_starter_runs_staged_training_and_combined_forward() {
        let path = temporary_path("gui-chimera-starter-training.txt");
        std::fs::write(
            &path,
            "chimera state matrix liv hidden state gated recurrence rosa sulora. ".repeat(2),
        )
        .unwrap();

        let draft = crate::architecture::ArchitectureDraft::chimera_starter();
        let runnable = draft
            .runnable_architecture()
            .expect("the GUI Chimera starter must be runnable");
        let composition = RecurrentCompositionConfig::from(&runnable);
        assert_eq!(
            composition.mixer_kinds,
            vec![
                RunnableMixerKind::StateMatrix,
                RunnableMixerKind::LivConvolution,
                RunnableMixerKind::TttE2eHiddenState,
                RunnableMixerKind::Rosa,
                RunnableMixerKind::GatedDeltaNet,
                RunnableMixerKind::Titans,
                RunnableMixerKind::Rma,
                RunnableMixerKind::JepaPredictor,
            ]
        );
        assert_eq!(
            composition.adapter_order,
            vec![PostStackAdapterKind::SuLora]
        );

        let cancellation = AtomicBool::new(false);
        let seed = 0xc41a_3e2a;
        let report = run_two_phase_pretraining_with_composition_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed,
                warmup_epochs: 1,
                context_length: 4,
                learning_rate: 0.08,
                evolve_seed: false,
                evolution_candidates: 1,
                epochs_per_evolution_candidate: 1,
            },
            composition.clone(),
            &cancellation,
            |_| {},
        )
        .expect("the GUI-selected Chimera composition must complete staged training");
        let trained = report.warmup.model;
        assert!(
            trained.ttt_e2e,
            "staged training must use support/query meta-training"
        );
        assert!(report.warmup.epochs_completed > 0);

        let mixer = trained.recurrent.as_ref().expect("recurrent starter model");
        assert_eq!(mixer.mixer_kind, RunnableMixerKind::StateMatrix);
        assert_eq!(
            mixer
                .additional_layers
                .iter()
                .map(|layer| layer.mixer_kind)
                .collect::<Vec<_>>(),
            composition.mixer_kinds[1..]
        );
        assert_eq!(mixer.adapter_order, composition.adapter_order);
        let trained_hidden_rate = mixer.additional_layers[1]
            .ttt_hidden_state
            .as_ref()
            .expect("GUI starter includes operational Hidden State")
            .inner_learning_rate;
        assert!(
            (crate::architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
                ..=crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0)
                .contains(&trained_hidden_rate)
        );

        let token_id = |character: char| {
            trained
                .vocabulary
                .iter()
                .position(|token| token == &character.to_string())
                .expect("starter corpus character must be in the vocabulary")
        };
        let context_ids = vec![token_id('c'), token_id('h'), token_id('i')];
        let example = RecurrentExample {
            context_bucket: context_bucket(
                &context_ids,
                trained.context_length,
                trained.context_buckets,
                trained.vocabulary.len(),
            ),
            context_ids: context_ids.clone(),
            target: token_id('m'),
        };
        let forward = recurrent_forward(&trained, &example);
        assert_eq!(forward.layer_caches.len(), 8);
        assert!(matches!(
            forward.layer_caches[0].cache,
            RecurrentLayerCache::StateMatrix(_)
        ));
        assert!(matches!(
            forward.layer_caches[1].cache,
            RecurrentLayerCache::Liv(_)
        ));
        assert!(matches!(
            forward.layer_caches[2].cache,
            RecurrentLayerCache::TttHiddenState(_)
        ));
        assert!(matches!(
            forward.layer_caches[3].cache,
            RecurrentLayerCache::Rosa { .. }
        ));
        assert!(matches!(
            forward.layer_caches[4].cache,
            RecurrentLayerCache::GatedDelta(_)
        ));
        assert!(matches!(
            forward.layer_caches[5].cache,
            RecurrentLayerCache::Titans(_)
        ));
        assert!(matches!(
            forward.layer_caches[6].cache,
            RecurrentLayerCache::Rma(_)
        ));
        assert!(matches!(
            forward.layer_caches[7].cache,
            RecurrentLayerCache::Jepa(_)
        ));
        assert!(forward.logits.iter().all(|logit| logit.is_finite()));
        assert!(forward.adapter_caches.is_empty());
        assert_eq!(
            forward
                .sulora_stack_cache
                .as_ref()
                .map(|cache| cache.after_layer_count),
            Some(3)
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn liv_causal_depthwise_convolution_uses_left_padding_and_expected_tap_order() {
        let mixer = LivConvolutionMixer {
            input_projection: vec![1.0, 1.0, 1.0],
            convolution_width: 3,
            convolution_weights: vec![1.0, 10.0, 100.0],
            output_projection: vec![1.0],
        };
        let inputs = vec![vec![1.0], vec![2.0], vec![3.0]];
        let (outputs, _) = liv_forward(&mixer, 1, 1, &inputs);
        assert_eq!(
            outputs.iter().map(|output| output[0]).collect::<Vec<_>>(),
            vec![100.0, 820.0, 2823.0]
        );
    }

    #[test]
    fn liv_configurable_kernel_width_controls_causal_history_and_padding() {
        let one_tap = LivConvolutionMixer {
            input_projection: vec![1.0, 1.0, 1.0],
            convolution_width: 1,
            convolution_weights: vec![2.0],
            output_projection: vec![1.0],
        };
        let inputs = vec![vec![1.0], vec![2.0]];
        let (outputs, _) = liv_forward(&one_tap, 1, 1, &inputs);
        assert_eq!(
            outputs.iter().map(|output| output[0]).collect::<Vec<_>>(),
            vec![2.0, 16.0]
        );

        let five_tap = LivConvolutionMixer {
            input_projection: vec![1.0, 1.0, 1.0],
            convolution_width: 5,
            convolution_weights: vec![1.0, 0.0, 0.0, 0.0, 0.0],
            output_projection: vec![1.0],
        };
        let inputs = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0]];
        let (outputs, _) = liv_forward(&five_tap, 1, 1, &inputs);
        assert_eq!(
            outputs.iter().map(|output| output[0]).collect::<Vec<_>>(),
            vec![0.0, 0.0, 0.0, 0.0, 5.0]
        );
    }

    #[test]
    fn liv_manual_gradients_match_centered_finite_differences() {
        let mixer = scalar_liv_mixer();
        let inputs = vec![vec![0.2], vec![-0.6], vec![0.5]];
        let upstream = [0.7];
        let objective = |candidate: &LivConvolutionMixer, sequence: &[Vec<f32>]| {
            let (outputs, _) = liv_forward(candidate, 1, 1, sequence);
            outputs.last().unwrap()[0] * upstream[0]
        };
        let (_, cache) = liv_forward(&mixer, 1, 1, &inputs);
        let gradients = liv_backward(&mixer, 1, 1, &cache, &upstream);
        let epsilon = 1e-3;
        let check_parameter_gradient =
            |values: &[f32],
             expected: &[f32],
             replace: fn(&mut LivConvolutionMixer) -> &mut Vec<f32>| {
                for (index, analytic) in expected.iter().copied().enumerate() {
                    let mut plus = mixer.clone();
                    let mut minus = mixer.clone();
                    replace(&mut plus)[index] += epsilon;
                    replace(&mut minus)[index] -= epsilon;
                    let numeric =
                        (objective(&plus, &inputs) - objective(&minus, &inputs)) / (2.0 * epsilon);
                    assert!(
                    (numeric - analytic).abs() < 2e-4,
                    "parameter {index}: numeric {numeric} vs analytic {analytic}; fixture length {}",
                    values.len()
                );
                }
            };
        check_parameter_gradient(
            &mixer.input_projection,
            &gradients.input_projection,
            |candidate| &mut candidate.input_projection,
        );
        check_parameter_gradient(
            &mixer.convolution_weights,
            &gradients.convolution_weights,
            |candidate| &mut candidate.convolution_weights,
        );
        check_parameter_gradient(
            &mixer.output_projection,
            &gradients.output_projection,
            |candidate| &mut candidate.output_projection,
        );
        for time in 0..inputs.len() {
            let mut plus = inputs.clone();
            let mut minus = inputs.clone();
            plus[time][0] += epsilon;
            minus[time][0] -= epsilon;
            let numeric = (objective(&mixer, &plus) - objective(&mixer, &minus)) / (2.0 * epsilon);
            assert!(
                (numeric - gradients.embeddings[time][0]).abs() < 2e-4,
                "input {time}: numeric {numeric} vs analytic {}",
                gradients.embeddings[time][0]
            );
        }
    }

    #[test]
    fn liv_wide_kernel_manual_gradients_match_centered_finite_differences() {
        let mut mixer = scalar_liv_mixer();
        mixer.convolution_width = 5;
        mixer.convolution_weights = vec![0.25, -0.18, 0.31, -0.12, 0.22];
        let inputs = vec![vec![0.2], vec![-0.6], vec![0.5], vec![-0.1], vec![0.7]];
        let upstream = [0.7];
        let objective = |candidate: &LivConvolutionMixer, sequence: &[Vec<f32>]| {
            let (outputs, _) = liv_forward(candidate, 1, 1, sequence);
            outputs.last().unwrap()[0] * upstream[0]
        };
        let (_, cache) = liv_forward(&mixer, 1, 1, &inputs);
        let gradients = liv_backward(&mixer, 1, 1, &cache, &upstream);
        let epsilon = 1e-3;
        for (index, analytic) in gradients.convolution_weights.iter().copied().enumerate() {
            let mut plus = mixer.clone();
            let mut minus = mixer.clone();
            plus.convolution_weights[index] += epsilon;
            minus.convolution_weights[index] -= epsilon;
            let numeric =
                (objective(&plus, &inputs) - objective(&minus, &inputs)) / (2.0 * epsilon);
            assert!((numeric - analytic).abs() < 2e-4);
        }
        for time in 0..inputs.len() {
            let mut plus = inputs.clone();
            let mut minus = inputs.clone();
            plus[time][0] += epsilon;
            minus[time][0] -= epsilon;
            let numeric = (objective(&mixer, &plus) - objective(&mixer, &minus)) / (2.0 * epsilon);
            assert!((numeric - gradients.embeddings[time][0]).abs() < 2e-4);
        }
    }

    #[test]
    fn two_phase_warmup_uses_three_way_split_and_reports_measured_example_rate() {
        let path = temporary_path("two-phase-warmup.txt");
        let corpus = "seeded models learn from bounded local examples. ".repeat(24);
        std::fs::write(&path, &corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let mut progress_updates = Vec::new();
        let selected_architecture = RecurrentArchitectureConfig {
            embedding_dim: 6,
            hidden_dim: 12,
            readout_rank: 3,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let report = run_two_phase_pretraining_with_architecture_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x5eed,
                warmup_epochs: 2,
                context_length: 4,
                learning_rate: 0.05,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            selected_architecture,
            &cancellation,
            |update| {
                if let TwoPhaseProgress::Warmup(point) = update {
                    progress_updates.push(point);
                }
            },
        )
        .unwrap();
        let _ = std::fs::remove_file(path);

        let character_count = normalize_seed_search_corpus(corpus.as_bytes())
            .chars()
            .count();
        let (training_end, validation_end) =
            split_boundaries(character_count, SplitPlan::SeedSearchThreeWay);
        assert_eq!(progress_updates.len(), 2);
        assert_eq!(report.warmup.epochs_completed, 2);
        assert!(report.evolution.is_none());
        assert!(report.evolution_error.is_none());
        assert!(report.dense_tanh_rnn_projection_control.is_none());
        assert!(report.tanh_rnn_projection_benchmark.is_none());
        assert_eq!(report.warmup.training_examples, training_end - 1);
        assert_eq!(
            report.warmup.validation_examples,
            validation_end - training_end
        );
        assert_eq!(
            report.warmup.model.architecture_label(),
            "character embedding + vanilla tanh recurrent mixer + seed-generated ternary readout + bounded full-parameter procedural TTT-E2E-inspired adaptation (exact second-order propagation through inner updates; ROSA route locally constant; not canonical TTT-E2E)"
        );
        assert!(report.warmup.model.ttt_e2e);
        let trained_mixer = report.warmup.model.recurrent.as_ref().unwrap();
        assert_eq!(report.warmup.model.rank, selected_architecture.readout_rank);
        assert_eq!(
            report.warmup.model.coefficients.len(),
            report.warmup.model.context_buckets * selected_architecture.readout_rank
        );
        assert_eq!(
            trained_mixer.embedding_dim,
            selected_architecture.embedding_dim
        );
        assert_eq!(trained_mixer.hidden_dim, selected_architecture.hidden_dim);
        let initial_mixer = initialize_recurrent_mixer_with_shape(
            0x5eed,
            report.warmup.model.vocabulary.len(),
            selected_architecture,
        );
        assert_ne!(trained_mixer.embeddings, initial_mixer.embeddings);
        assert_ne!(trained_mixer.input_weights, initial_mixer.input_weights);
        assert_ne!(
            trained_mixer.recurrent_weights,
            initial_mixer.recurrent_weights
        );
        assert!(report.warmup.model.parameter_count() > report.warmup.model.coefficients.len());
        assert!(progress_updates.iter().all(|point| {
            point.elapsed_seconds.is_finite()
                && point.elapsed_seconds > 0.0
                && point.training_examples_per_second.is_finite()
                && point.training_examples_per_second > 0.0
        }));
    }

    #[test]
    fn compact_staged_training_reports_same_seed_dense_quality_payload_and_inference_controls() {
        let path = temporary_path("two-phase-compact-dense-control.txt");
        let corpus = "seeded models learn from bounded local examples. ".repeat(24);
        std::fs::write(&path, &corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let architecture = RecurrentCompositionConfig::from(RecurrentArchitectureConfig {
            embedding_dim: 4,
            hidden_dim: 8,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        });
        let mut dense_control_progress = 0;
        let report = run_two_phase_pretraining_with_composition_and_projection_mode_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x5eed,
                warmup_epochs: 1,
                context_length: 3,
                learning_rate: 0.05,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            architecture,
            TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
            &cancellation,
            |update| {
                if matches!(update, TwoPhaseProgress::DenseProjectionControl(_)) {
                    dense_control_progress += 1;
                }
            },
        )
        .unwrap();
        let _ = std::fs::remove_file(path);

        let control = report.dense_tanh_rnn_projection_control.unwrap();
        assert_eq!(dense_control_progress, 1);
        assert_eq!(report.warmup.epochs_completed, 1);
        assert_eq!(control.epochs_completed, 1);
        assert_eq!(control.training_examples, report.warmup.training_examples);
        assert_eq!(
            control.validation_examples,
            report.warmup.validation_examples
        );
        assert_eq!(
            control.independent_test_examples,
            report.independent_test_examples
        );
        assert_eq!(control.test.seed, report.warmup_test.seed);
        assert!(report.warmup_test.loss.is_finite());
        assert!(control.test.loss.is_finite());
        assert!(report.tanh_rnn_projection_benchmark.is_some());
        assert!(
            report
                .warmup
                .model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights
                > 0
        );
        assert_eq!(control.storage.generated_tanh_rnn_projection_weights, 0);
        assert!(
            report
                .warmup
                .model
                .seed_weight_storage_profile()
                .raw_stored_model_payload_bytes()
                < control.storage.raw_stored_model_payload_bytes()
        );
    }

    #[test]
    fn staged_training_rejects_invalid_architecture_before_reading_corpus() {
        let config = TwoPhaseTrainingConfig {
            seed: 0x5eed,
            warmup_epochs: 1,
            context_length: 4,
            learning_rate: 0.05,
            evolve_seed: false,
            evolution_candidates: 1,
            epochs_per_evolution_candidate: 1,
        };
        let invalid_architectures = [
            RecurrentArchitectureConfig {
                embedding_dim: 0,
                hidden_dim: 1,
                readout_rank: 1,
                mixer_kind: RunnableMixerKind::TanhRnn,
                adapter: None,
                moslora_adapter: None,
                sulora_adapter: None,
                rosa_adapter: false,
                rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            },
            RecurrentArchitectureConfig {
                embedding_dim: 1,
                hidden_dim: MAX_RUNNABLE_HIDDEN_DIM + 1,
                readout_rank: 1,
                mixer_kind: RunnableMixerKind::TanhRnn,
                adapter: None,
                moslora_adapter: None,
                sulora_adapter: None,
                rosa_adapter: false,
                rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            },
            RecurrentArchitectureConfig {
                embedding_dim: 1,
                hidden_dim: 1,
                readout_rank: 0,
                mixer_kind: RunnableMixerKind::TanhRnn,
                adapter: None,
                moslora_adapter: None,
                sulora_adapter: None,
                rosa_adapter: false,
                rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            },
            RecurrentArchitectureConfig {
                embedding_dim: MAX_RUNNABLE_EMBEDDING_DIM + 1,
                hidden_dim: 1,
                readout_rank: MAX_RUNNABLE_READOUT_RANK + 1,
                mixer_kind: RunnableMixerKind::TanhRnn,
                adapter: None,
                moslora_adapter: None,
                sulora_adapter: None,
                rosa_adapter: false,
                rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            },
        ];
        let cancellation = AtomicBool::new(false);

        for architecture in invalid_architectures {
            let error = run_two_phase_pretraining_with_architecture_cancellable(
                Path::new("missing-corpus-must-not-be-opened.txt"),
                config,
                architecture,
                &cancellation,
                |_| {},
            )
            .unwrap_err();
            assert!(error.contains("embedding dimensions"));
        }
        let invalid_adapter = RecurrentArchitectureConfig {
            embedding_dim: 1,
            hidden_dim: 1,
            readout_rank: 1,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: Some(SeededAdapterConfig {
                rank: 2,
                seed_count: 1,
            }),
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let error = run_two_phase_pretraining_with_architecture_cancellable(
            Path::new("missing-corpus-must-not-be-opened.txt"),
            config,
            invalid_adapter,
            &cancellation,
            |_| {},
        )
        .unwrap_err();
        assert!(error.contains("seeded adapter supports"));

        let conflicting_adapters = RecurrentArchitectureConfig {
            embedding_dim: 1,
            hidden_dim: 1,
            readout_rank: 1,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: Some(SeededAdapterConfig {
                rank: 1,
                seed_count: 1,
            }),
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: true,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let composed = RecurrentCompositionConfig::from(conflicting_adapters);
        assert_eq!(
            composed.effective_adapter_order(),
            vec![
                PostStackAdapterKind::SeededLegacy,
                PostStackAdapterKind::Rosa
            ]
        );
        assert!(composed.validate().is_ok());
    }

    #[test]
    fn staged_training_learns_adapter_and_v5_checkpoint_continuation_preserve_it() {
        let path = temporary_path("seeded-adapter-training.txt");
        let checkpoint = temporary_path("seeded-adapter-checkpoint.json");
        let legacy_checkpoint = temporary_path("seeded-adapter-v3-checkpoint.json");
        let legacy_v4_checkpoint = temporary_path("seeded-adapter-v4-checkpoint.json");
        let corpus = "a small composable model learns its recurrent context. ".repeat(24);
        std::fs::write(&path, &corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let architecture = RecurrentArchitectureConfig {
            embedding_dim: 5,
            hidden_dim: 6,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: Some(SeededAdapterConfig {
                rank: 2,
                seed_count: 3,
            }),
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let trained = run_two_phase_pretraining_with_architecture_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x5eed_adab,
                warmup_epochs: 2,
                context_length: 4,
                learning_rate: 0.05,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            architecture,
            &cancellation,
            |_| {},
        )
        .unwrap()
        .warmup
        .model;
        let mixer = trained.recurrent.as_ref().unwrap();
        let adapter = mixer.adapter.as_ref().unwrap();
        assert_eq!(adapter.config(), architecture.adapter.unwrap());
        assert!(adapter.output_factors.iter().any(|value| *value != 0.0));
        let initial = initialize_recurrent_mixer_with_shape(
            trained.seed,
            trained.vocabulary.len(),
            architecture,
        );
        assert_ne!(
            adapter.input_factors,
            initial.adapter.unwrap().input_factors
        );
        assert!(trained
            .architecture_label()
            .contains("seeded multi-branch low-rank adapter"));

        save_checkpoint(&checkpoint, &trained).unwrap();
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, trained);
        let mut legacy_model = trained.clone();
        legacy_model.ttt_e2e = false;
        legacy_model.recurrent.as_mut().unwrap().adapter = None;
        legacy_model
            .recurrent
            .as_mut()
            .unwrap()
            .adapter_order
            .clear();
        let mut legacy_payload: serde_json::Value =
            serde_json::from_slice(&encode_checkpoint(&legacy_model).unwrap()).unwrap();
        legacy_payload["version"] = serde_json::json!(3);
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("adapter");
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("mixer_kind");
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("liv");
        std::fs::write(
            &legacy_checkpoint,
            serde_json::to_vec(&legacy_payload).unwrap(),
        )
        .unwrap();
        assert_eq!(load_checkpoint(&legacy_checkpoint).unwrap(), legacy_model);
        let mut legacy_v4_payload = legacy_payload.clone();
        legacy_v4_payload["version"] = serde_json::json!(4);
        std::fs::write(
            &legacy_v4_checkpoint,
            serde_json::to_vec(&legacy_v4_payload).unwrap(),
        )
        .unwrap();
        assert_eq!(
            load_checkpoint(&legacy_v4_checkpoint).unwrap(),
            legacy_model
        );
        let continued = continue_training_from_model(&path, loaded, 1, 0.03, |_| {}).unwrap();
        let continued_adapter = continued.model.recurrent.unwrap().adapter.unwrap();
        assert_eq!(continued_adapter.config(), architecture.adapter.unwrap());
        assert!(continued_adapter
            .output_factors
            .iter()
            .any(|value| *value != 0.0));
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(legacy_checkpoint);
        let _ = std::fs::remove_file(legacy_v4_checkpoint);
    }

    #[test]
    fn configurable_liv_width_trains_round_trips_and_migrates_v21() {
        let mut model = liv_width_test_model(5);
        validate_model(&model).unwrap();
        let initial = model
            .recurrent
            .as_ref()
            .unwrap()
            .liv
            .as_ref()
            .unwrap()
            .clone();
        assert_eq!(initial.convolution_width, 5);
        assert_eq!(initial.convolution_weights.len(), 10);
        let context_ids = vec![1, 2, 1, 2, 1];
        let example = RecurrentExample {
            context_bucket: context_bucket(
                &context_ids,
                model.context_length,
                model.context_buckets,
                3,
            ),
            context_ids,
            target: 2,
        };
        let probabilities = recurrent_probabilities(&model, &example.context_ids);
        assert!(probabilities
            .iter()
            .all(|probability| probability.is_finite()));
        train_recurrent_one(&mut model, &example, 0.03);
        let trained_liv = model.recurrent.as_ref().unwrap().liv.as_ref().unwrap();
        assert_eq!(trained_liv.convolution_width, 5);
        assert!(
            trained_liv
                .input_projection
                .iter()
                .zip(&initial.input_projection)
                .any(|(after, before)| after != before)
                || trained_liv
                    .convolution_weights
                    .iter()
                    .zip(&initial.convolution_weights)
                    .any(|(after, before)| after != before)
                || trained_liv
                    .output_projection
                    .iter()
                    .zip(&initial.output_projection)
                    .any(|(after, before)| after != before)
        );

        let checkpoint = temporary_path("liv-width-v22.json");
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["liv"]["convolution_width"], 5);
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), model);

        let legacy_checkpoint = temporary_path("liv-width-v21.json");
        let legacy_model = liv_width_test_model(3);
        let mut legacy_payload: serde_json::Value =
            serde_json::from_slice(&encode_checkpoint(&legacy_model).unwrap()).unwrap();
        legacy_payload["version"] = serde_json::json!(21);
        legacy_payload["recurrent"]["liv"]
            .as_object_mut()
            .unwrap()
            .remove("convolution_width");
        std::fs::write(
            &legacy_checkpoint,
            serde_json::to_vec(&legacy_payload).unwrap(),
        )
        .unwrap();
        assert_eq!(load_checkpoint(&legacy_checkpoint).unwrap(), legacy_model);
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(legacy_checkpoint);
    }

    #[test]
    fn liv_staged_training_updates_mixer_and_v6_checkpoint_continues_it() {
        let path = temporary_path("liv-training.txt");
        let checkpoint = temporary_path("liv-checkpoint.json");
        let corpus = "causal local filters learn short recurrent patterns. ".repeat(30);
        std::fs::write(&path, &corpus).unwrap();
        let architecture = RecurrentArchitectureConfig {
            embedding_dim: 4,
            hidden_dim: 4,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::LivConvolution,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let cancellation = AtomicBool::new(false);
        let trained = run_two_phase_pretraining_with_architecture_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x11_1f_4d,
                warmup_epochs: 2,
                context_length: 4,
                learning_rate: 0.08,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            architecture,
            &cancellation,
            |_| {},
        )
        .unwrap()
        .warmup
        .model;
        let mixer = trained.recurrent.as_ref().unwrap();
        assert_eq!(mixer.mixer_kind, RunnableMixerKind::LivConvolution);
        assert!(mixer.input_weights.is_empty());
        assert!(mixer.recurrent_weights.is_empty());
        assert!(mixer.hidden_bias.is_empty());
        let liv = mixer.liv.as_ref().unwrap();
        let initial = initialize_recurrent_mixer_with_shape(
            trained.seed,
            trained.vocabulary.len(),
            architecture,
        );
        let initial_liv = initial.liv.unwrap();
        assert_ne!(liv.input_projection, initial_liv.input_projection);
        assert_ne!(liv.convolution_weights, initial_liv.convolution_weights);
        assert_ne!(liv.output_projection, initial_liv.output_projection);
        assert_ne!(mixer.embeddings, initial.embeddings);
        assert!(trained.architecture_label().contains("LFM2/LIV-inspired"));

        save_checkpoint(&checkpoint, &trained).unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["mixer_kind"], "liv_convolution");
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, trained);

        let continued = continue_training_from_model(&path, loaded, 1, 0.04, |_| {}).unwrap();
        let continued_mixer = continued.model.recurrent.as_ref().unwrap();
        assert_eq!(
            continued_mixer.mixer_kind,
            RunnableMixerKind::LivConvolution
        );
        assert_ne!(
            continued_mixer.liv.as_ref().unwrap().output_projection,
            mixer.liv.as_ref().unwrap().output_projection
        );
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn gated_delta_training_learns_with_adapter_and_v6_checkpoint_continuation() {
        let path = temporary_path("gated-delta-training.txt");
        let checkpoint = temporary_path("gated-delta-checkpoint.json");
        let legacy_v5 = temporary_path("gated-delta-legacy-v5.json");
        let corpus = "gated memory layers learn through a bounded recurrent state. ".repeat(30);
        std::fs::write(&path, &corpus).unwrap();
        let architecture = RecurrentArchitectureConfig {
            embedding_dim: 4,
            hidden_dim: 4,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::GatedDeltaNet,
            adapter: Some(SeededAdapterConfig {
                rank: 2,
                seed_count: 2,
            }),
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let cancellation = AtomicBool::new(false);
        let trained = run_two_phase_pretraining_with_architecture_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x6a7e_d311,
                warmup_epochs: 2,
                context_length: 4,
                learning_rate: 0.08,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            architecture,
            &cancellation,
            |_| {},
        )
        .unwrap()
        .warmup
        .model;
        validate_model(&trained).unwrap();
        let mixer = trained.recurrent.as_ref().unwrap();
        assert_eq!(mixer.mixer_kind, RunnableMixerKind::GatedDeltaNet);
        assert!(mixer.input_weights.is_empty());
        assert!(mixer.recurrent_weights.is_empty());
        assert!(mixer.hidden_bias.is_empty());
        assert!(mixer.liv.is_none());
        let gated_delta = mixer.gated_delta.as_ref().unwrap();
        let initial = initialize_recurrent_mixer_with_shape(
            trained.seed,
            trained.vocabulary.len(),
            architecture,
        );
        let initial_gated_delta = initial.gated_delta.as_ref().unwrap();
        assert_ne!(
            gated_delta.qkv_projection,
            initial_gated_delta.qkv_projection
        );
        assert_ne!(mixer.embeddings, initial.embeddings);
        let adapter = mixer.adapter.as_ref().unwrap();
        assert_eq!(adapter.config(), architecture.adapter.unwrap());
        assert!(adapter.output_factors.iter().any(|value| *value != 0.0));
        assert!(trained
            .architecture_label()
            .contains("trainable projected Gated DeltaNet"));

        save_checkpoint(&checkpoint, &trained).unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["mixer_kind"], "gated_delta_net");
        assert_eq!(
            payload["recurrent"]["gated_delta"]["qk_l2_normalization"],
            true
        );
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, trained);
        let continued = continue_training_from_model(&path, loaded, 1, 0.04, |_| {}).unwrap();
        let continued_mixer = continued.model.recurrent.as_ref().unwrap();
        assert_eq!(continued_mixer.mixer_kind, RunnableMixerKind::GatedDeltaNet);
        assert_ne!(
            continued_mixer.gated_delta.as_ref().unwrap().qkv_projection,
            gated_delta.qkv_projection
        );
        assert!(continued_mixer
            .adapter
            .as_ref()
            .unwrap()
            .output_factors
            .iter()
            .any(|value| *value != 0.0));

        let mut legacy_model = recurrent_test_model();
        let mut legacy_payload: serde_json::Value =
            serde_json::from_slice(&encode_checkpoint(&legacy_model).unwrap()).unwrap();
        legacy_payload["version"] = serde_json::json!(5);
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("gated_delta");
        std::fs::write(&legacy_v5, serde_json::to_vec(&legacy_payload).unwrap()).unwrap();
        legacy_model.recurrent.as_mut().unwrap().gated_delta = None;
        assert_eq!(load_checkpoint(&legacy_v5).unwrap(), legacy_model);

        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(legacy_v5);
    }

    #[test]
    fn v24_gated_delta_checkpoint_without_qk_flag_preserves_raw_projection_behavior() {
        let checkpoint = temporary_path("gated-delta-v24-compat.json");
        let mut expected = recurrent_test_model();
        let architecture = RecurrentArchitectureConfig {
            embedding_dim: 2,
            hidden_dim: 4,
            readout_rank: expected.rank,
            mixer_kind: RunnableMixerKind::GatedDeltaNet,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        expected.recurrent = Some(initialize_recurrent_mixer_with_shape(
            expected.seed,
            expected.vocabulary.len(),
            architecture,
        ));
        expected
            .recurrent
            .as_mut()
            .unwrap()
            .gated_delta
            .as_mut()
            .unwrap()
            .qk_l2_normalization = false;

        let mut payload: serde_json::Value =
            serde_json::from_slice(&encode_checkpoint(&expected).unwrap()).unwrap();
        payload["version"] = serde_json::json!(24);
        payload["recurrent"]["gated_delta"]
            .as_object_mut()
            .unwrap()
            .remove("qk_l2_normalization");
        std::fs::write(&checkpoint, serde_json::to_vec(&payload).unwrap()).unwrap();

        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, expected);
        assert!(
            !loaded
                .recurrent
                .as_ref()
                .unwrap()
                .gated_delta
                .as_ref()
                .unwrap()
                .qk_l2_normalization
        );
        let example = RecurrentExample {
            context_ids: vec![1, 2],
            context_bucket: context_bucket(&[1, 2], loaded.context_length, 2, 3),
            target: 2,
        };
        assert_eq!(
            recurrent_cross_entropy_loss(&loaded, &example, None),
            recurrent_cross_entropy_loss(&expected, &example, None)
        );
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn recurrent_final_test_tail_cannot_change_training_or_selection_model() {
        let path = temporary_path("recurrent-test-isolation.txt");
        let prefix = "The same training and selection text is used for both runs. ".repeat(18);
        let prefix = prefix.chars().take(850).collect::<String>();
        let first_corpus = format!("{prefix}{}", ' '.to_string().repeat(150));
        let changed_test = format!("{prefix}{}", '♞'.to_string().repeat(150));
        let config = TwoPhaseTrainingConfig {
            seed: 0x5eed_c0de,
            warmup_epochs: 1,
            context_length: 4,
            learning_rate: 0.04,
            evolve_seed: false,
            evolution_candidates: 2,
            epochs_per_evolution_candidate: 1,
        };
        let cancellation = AtomicBool::new(false);
        std::fs::write(&path, first_corpus).unwrap();
        let first =
            run_two_phase_pretraining_cancellable(&path, config, &cancellation, |_| {}).unwrap();
        std::fs::write(&path, changed_test).unwrap();
        let second =
            run_two_phase_pretraining_cancellable(&path, config, &cancellation, |_| {}).unwrap();
        let _ = std::fs::remove_file(path);

        assert_eq!(first.warmup.model, second.warmup.model);
        assert_eq!(first.warmup.history.len(), second.warmup.history.len());
        for (first_epoch, second_epoch) in first.warmup.history.iter().zip(&second.warmup.history) {
            assert_eq!(first_epoch.epoch, second_epoch.epoch);
            assert_eq!(first_epoch.train_loss, second_epoch.train_loss);
            assert_eq!(first_epoch.validation_loss, second_epoch.validation_loss);
        }
        assert_eq!(
            first.warmup.final_train_loss,
            second.warmup.final_train_loss
        );
        assert_eq!(
            first.warmup.final_validation_loss,
            second.warmup.final_validation_loss
        );
        assert_ne!(first.warmup_test.loss, second.warmup_test.loss);
    }

    #[test]
    fn mutated_seed_candidate_preserves_warmup_coefficients_and_model_shape() {
        let model = SeededContextModel {
            seed: 0x5eed,
            rank: BASIS_RANK,
            context_length: 4,
            context_buckets: CONTEXT_BUCKET_COUNT,
            vocabulary: vec!["<unk>".to_string(), "a".to_string(), "b".to_string()],
            coefficients: (0..CONTEXT_BUCKET_COUNT * BASIS_RANK)
                .map(|index| index as f32 / 100.0)
                .collect(),
            bias: vec![0.1, -0.2, 0.3],
            ttt_e2e: false,
            recurrent: None,
            media_projectors: None,
            tokenizer: None,
        };
        let mut rng = SplitMix64(model.seed ^ 0x4556_4f4c_5554_494f);
        let candidate = mutate_model_seed(&model, &mut rng);

        assert_ne!(candidate.seed, model.seed);
        assert_eq!(candidate.coefficients, model.coefficients);
        assert_eq!(candidate.bias, model.bias);
        assert_eq!(candidate.vocabulary, model.vocabulary);
        assert_eq!(candidate.context_length, model.context_length);
        assert_eq!(candidate.context_buckets, model.context_buckets);
    }

    #[test]
    fn two_phase_evolution_continues_warmup_and_cancellation_spans_both_phases() {
        let path = temporary_path("two-phase-evolution.txt");
        let corpus = "seeded models learn from bounded local examples. ".repeat(24);
        std::fs::write(&path, corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let selected_architecture = RecurrentArchitectureConfig {
            embedding_dim: 5,
            hidden_dim: 9,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let report = run_two_phase_pretraining_with_architecture_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x5eed_c0de,
                warmup_epochs: 1,
                context_length: 4,
                learning_rate: 0.05,
                evolve_seed: true,
                evolution_candidates: 3,
                epochs_per_evolution_candidate: 1,
            },
            selected_architecture,
            &cancellation,
            |update| {
                if matches!(update, TwoPhaseProgress::Evolution(_)) {
                    cancellation.store(true, Ordering::Relaxed);
                }
            },
        )
        .unwrap();
        let _ = std::fs::remove_file(path);

        let evolution = report.evolution.unwrap();
        assert!(!report.warmup.cancelled);
        assert_eq!(evolution.warmup_model, report.warmup.model);
        assert_eq!(report.warmup.model.rank, selected_architecture.readout_rank);
        let warmup_mixer = report.warmup.model.recurrent.as_ref().unwrap();
        assert_eq!(
            warmup_mixer.embedding_dim,
            selected_architecture.embedding_dim
        );
        assert_eq!(warmup_mixer.hidden_dim, selected_architecture.hidden_dim);
        assert!(evolution.cancelled);
        assert_eq!(evolution.total_candidate_fits, 1);
        assert_eq!(evolution.evolutionary.candidates.len(), 1);
        let evolved_mixer = evolution
            .evolutionary
            .best_model
            .recurrent
            .as_ref()
            .unwrap();
        assert_eq!(
            evolved_mixer.embedding_dim,
            selected_architecture.embedding_dim
        );
        assert_eq!(evolved_mixer.hidden_dim, selected_architecture.hidden_dim);
        assert_eq!(
            evolution.evolutionary.best_model.rank,
            selected_architecture.readout_rank
        );
        assert_ne!(
            evolution.evolutionary.candidates[0].seed,
            report.warmup.model.seed
        );
        assert!(evolution.independent_test_examples > 0);
    }

    #[test]
    fn evolved_seed_continues_recurrent_parameters_and_checkpointed_model_runs_inference() {
        let path = temporary_path("recurrent-evolution.txt");
        let checkpoint = temporary_path("recurrent-model.json");
        let corpus =
            "recurrent embeddings and mixer weights learn character sequences. ".repeat(20);
        std::fs::write(&path, &corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let selected_architecture = RecurrentArchitectureConfig {
            embedding_dim: 5,
            hidden_dim: 10,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
        };
        let warmup = run_two_phase_pretraining_with_architecture_cancellable(
            &path,
            TwoPhaseTrainingConfig {
                seed: 0x5eed_c0de,
                warmup_epochs: 1,
                context_length: 4,
                learning_rate: 0.04,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            selected_architecture,
            &cancellation,
            |_| {},
        )
        .unwrap()
        .warmup
        .model;
        assert_eq!(warmup.rank, selected_architecture.readout_rank);
        let warmup_mixer = warmup.recurrent.as_ref().unwrap();
        assert_eq!(
            warmup_mixer.embedding_dim,
            selected_architecture.embedding_dim
        );
        assert_eq!(warmup_mixer.hidden_dim, selected_architecture.hidden_dim);
        let mut rng = SplitMix64(warmup.seed ^ 0x4556_4f4c_5554_494f);
        let mutated = mutate_model_seed(&warmup, &mut rng);
        let before = mutated.clone();
        let snapshot = corpus.as_bytes().to_vec();
        let continued = train_corpus_file_inner(
            TrainingRequest {
                path: &path,
                corpus_snapshot: Some(&snapshot),
                epochs: 1,
                seed: mutated.seed,
                learning_rate: 0.04,
                context_length: mutated.context_length,
                split_plan: SplitPlan::SeedSearchThreeWay,
                initial_model: Some(mutated),
                cancellation: Some(&cancellation),
            },
            |_| {},
        )
        .unwrap();
        assert!(continued.continued_from_existing_model);
        assert_eq!(continued.model.seed, before.seed);
        assert_ne!(continued.model.coefficients, before.coefficients);
        assert_ne!(continued.model.recurrent, before.recurrent);
        assert_eq!(continued.model.rank, selected_architecture.readout_rank);
        let continued_mixer = continued.model.recurrent.as_ref().unwrap();
        assert_eq!(
            continued_mixer.embedding_dim,
            selected_architecture.embedding_dim
        );
        assert_eq!(continued_mixer.hidden_dim, selected_architecture.hidden_dim);

        save_checkpoint(&checkpoint, &continued.model).unwrap();
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, continued.model);
        let loaded_mixer = loaded.recurrent.as_ref().unwrap();
        assert_eq!(
            loaded_mixer.embedding_dim,
            selected_architecture.embedding_dim
        );
        assert_eq!(loaded_mixer.hidden_dim, selected_architecture.hidden_dim);
        assert!(predict_next_character(&loaded, "recur", 3).is_ok());
        assert_eq!(
            generate_text(&loaded, "recurrent", 32, 0.8, 19).unwrap(),
            generate_text(&continued.model, "recurrent", 32, 0.8, 19).unwrap()
        );
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn corpus_training_is_reproducible_and_reports_held_out_metrics() {
        let path = temporary_path("corpus.txt");
        let corpus =
            "seed models learn compact weights and predict the next character. ".repeat(40);
        std::fs::write(&path, corpus).unwrap();
        let first = train_corpus_file(&path, 8, 0x5eed, 0.08, 4, |_| {}).unwrap();
        let second = train_corpus_file(&path, 8, 0x5eed, 0.08, 4, |_| {}).unwrap();
        let _ = std::fs::remove_file(path);

        assert_eq!(first.training_examples, second.training_examples);
        assert_eq!(first.validation_examples, second.validation_examples);
        assert_eq!(first.final_train_loss, second.final_train_loss);
        assert_eq!(first.model, second.model);
        assert!(first.final_train_loss < first.initial_train_loss);
        assert!(first.validation_examples > 0);
        assert_eq!(first.model.context_length, 4);
        assert_eq!(first.model.context_buckets, CONTEXT_BUCKET_COUNT);
        assert!(first.model.vocabulary.len() <= MAX_VOCAB);
        assert_eq!(
            first.model.coefficients.len(),
            first.model.context_buckets * BASIS_RANK
        );
    }

    #[test]
    fn seed_optimizer_comparison_uses_matched_reproducible_candidate_budgets() {
        let path = temporary_path("optimizer-compare.txt");
        let corpus =
            "seed models learn compact weights and predict the next character. ".repeat(12);
        std::fs::write(&path, &corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let config = SeedOptimizerComparisonConfig {
            initial_seed: 0x5eed_c0de,
            candidates_per_optimizer: 2,
            epochs_per_candidate: 1,
            learning_rate: 0.05,
            context_length: 4,
        };
        let first =
            compare_seed_optimizers_on_corpus(&path, config, &cancellation, |_| {}).unwrap();
        let second =
            compare_seed_optimizers_on_corpus(&path, config, &cancellation, |_| {}).unwrap();
        let snapshot_stable =
            compare_seed_optimizers_on_corpus(&path, config, &cancellation, |status| {
                if status.starts_with("Fixed-seed baseline") {
                    std::fs::write(&path, "a different corpus now".repeat(40)).unwrap();
                }
            })
            .unwrap();
        let _ = std::fs::remove_file(path);

        assert!(!first.cancelled);
        assert_eq!(first.candidates_per_optimizer, 2);
        assert_eq!(first.epochs_per_candidate, 1);
        assert_eq!(first.total_candidate_fits, 5); // shared baseline + 2 + 2
        assert_eq!(first.spsa.candidates.len(), 2);
        assert_eq!(first.evolutionary.candidates.len(), 2);
        assert_eq!(first.spsa.steps_completed, 1);
        assert_eq!(first.evolutionary.steps_completed, 2);
        assert_eq!(first.baseline_model.seed, first.baseline.seed);
        assert!(first.spsa.candidates[..2].iter().all(|candidate| {
            let flipped_bits = (candidate.seed ^ first.baseline.seed).count_ones();
            (1..32).contains(&flipped_bits)
        }));
        assert_eq!(first.spsa.best_model.seed, first.spsa.best.seed);
        assert_eq!(
            first.evolutionary.best_model.seed,
            first.evolutionary.best.seed
        );
        assert_eq!(first.baseline, second.baseline);
        assert_eq!(first.spsa.candidates, second.spsa.candidates);
        assert_eq!(
            first.evolutionary.candidates,
            second.evolutionary.candidates
        );
        assert_eq!(first.spsa.best_model, second.spsa.best_model);
        assert_eq!(
            first.evolutionary.best_model,
            second.evolutionary.best_model
        );
        assert_eq!(first, snapshot_stable);
    }

    #[test]
    fn seed_search_final_test_tail_cannot_change_candidate_or_validation_results() {
        let path = temporary_path("final-test-isolation.txt");
        let training_and_validation = "a".repeat(850);
        let first_corpus = format!("{training_and_validation}{}", "a".repeat(150));
        let changed_test_corpus = format!("{training_and_validation}{}", "b".repeat(150));
        let cancellation = AtomicBool::new(false);
        let config = SeedOptimizerComparisonConfig {
            initial_seed: 0x5eed_c0de,
            candidates_per_optimizer: 2,
            epochs_per_candidate: 1,
            learning_rate: 0.05,
            context_length: 2,
        };

        std::fs::write(&path, first_corpus).unwrap();
        let first =
            compare_seed_optimizers_on_corpus(&path, config, &cancellation, |_| {}).unwrap();
        std::fs::write(&path, changed_test_corpus).unwrap();
        let changed_test =
            compare_seed_optimizers_on_corpus(&path, config, &cancellation, |_| {}).unwrap();
        let _ = std::fs::remove_file(path);

        assert_eq!(first.baseline, changed_test.baseline);
        assert_eq!(first.baseline_model, changed_test.baseline_model);
        assert_eq!(first.spsa.candidates, changed_test.spsa.candidates);
        assert_eq!(first.spsa.best, changed_test.spsa.best);
        assert_eq!(first.spsa.best_model, changed_test.spsa.best_model);
        assert_eq!(
            first.evolutionary.candidates,
            changed_test.evolutionary.candidates
        );
        assert_eq!(first.evolutionary.best, changed_test.evolutionary.best);
        assert_eq!(
            first.evolutionary.best_model,
            changed_test.evolutionary.best_model
        );
        assert_eq!(first.independent_test.examples, 150);
        assert_eq!(changed_test.independent_test.examples, 150);
        assert_ne!(
            first.independent_test.baseline.loss,
            changed_test.independent_test.baseline.loss
        );
    }

    #[test]
    fn seed_optimizer_comparison_cancellation_returns_a_labeled_partial_report() {
        let path = temporary_path("optimizer-cancel.txt");
        std::fs::write(
            &path,
            "seed models learn compact weights and predict the next character. ".repeat(12),
        )
        .unwrap();
        let cancellation = AtomicBool::new(false);
        let config = SeedOptimizerComparisonConfig {
            initial_seed: 0x5eed_c0de,
            candidates_per_optimizer: 2,
            epochs_per_candidate: 1,
            learning_rate: 0.05,
            context_length: 4,
        };
        let report = compare_seed_optimizers_on_corpus(&path, config, &cancellation, |status| {
            if status.starts_with("Fixed-seed baseline") {
                cancellation.store(true, Ordering::Relaxed);
            }
        })
        .unwrap();
        let _ = std::fs::remove_file(path);

        assert!(report.cancelled);
        assert_eq!(report.total_candidate_fits, 1);
        assert!(report.spsa.candidates.is_empty());
        assert!(report.evolutionary.candidates.is_empty());
        assert_eq!(report.baseline_model.seed, 0x5eed_c0de);
    }

    #[test]
    fn checkpoint_rejects_legacy_standalone_rwkv_payloads() {
        let path = temporary_path("standalone-rwkv-rejected.json");
        let tensor_payload = json!({
            "format": "synthexis-keimkern-seeded-context",
            "version": 23,
            "recurrent": {"mixer_kind": "tanh_rnn", "rwkv7": {"projection": [0.1]}}
        });
        std::fs::write(&path, serde_json::to_vec(&tensor_payload).unwrap()).unwrap();
        let error = load_checkpoint(&path).unwrap_err();
        assert!(error.contains("standalone RWKV-7 layer"));
        let kind_payload = json!({
            "format": "synthexis-keimkern-seeded-context",
            "version": 23,
            "recurrent": {"mixer_kind": "rwkv7_fast_weight", "rwkv7": null}
        });
        std::fs::write(&path, serde_json::to_vec(&kind_payload).unwrap()).unwrap();
        let error = load_checkpoint(&path).unwrap_err();
        assert!(error.contains("standalone RWKV-7 layer"));
        let _ = std::fs::remove_file(path);
    }
    #[test]
    fn state_matrix_checkpoint_uses_distinct_discriminator_and_rejects_mismatch() {
        let checkpoint = temporary_path("state-matrix-v30.json");
        let mut model = recurrent_test_model();
        model.recurrent = Some(initialize_recurrent_mixer_with_shape(
            model.seed,
            model.vocabulary.len(),
            RecurrentArchitectureConfig {
                embedding_dim: 2,
                hidden_dim: 3,
                readout_rank: model.rank,
                mixer_kind: RunnableMixerKind::StateMatrix,
                adapter: None,
                moslora_adapter: None,
                sulora_adapter: None,
                rosa_adapter: false,
                rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            },
        ));
        let mixer = model.recurrent.as_ref().unwrap();
        assert!(mixer.state_matrix.is_some());
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["mixer_kind"], "state_matrix_v1");
        assert!(payload["recurrent"]["state_matrix"].is_object());
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), model);

        let mut mismatched = payload.clone();
        mismatched["recurrent"]["mixer_kind"] = json!("tanh_rnn");
        std::fs::write(&checkpoint, serde_json::to_vec(&mismatched).unwrap()).unwrap();
        assert!(load_checkpoint(&checkpoint)
            .unwrap_err()
            .contains("State Matrix tensors for a different mixer kind"));

        let mut missing = payload.clone();
        missing["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("state_matrix");
        std::fs::write(&checkpoint, serde_json::to_vec(&missing).unwrap()).unwrap();
        assert!(load_checkpoint(&checkpoint)
            .unwrap_err()
            .contains("State Matrix tensors are missing"));

        let mut unsupported_legacy_version = payload;
        unsupported_legacy_version["version"] = json!(28);
        std::fs::write(
            &checkpoint,
            serde_json::to_vec(&unsupported_legacy_version).unwrap(),
        )
        .unwrap();
        assert!(load_checkpoint(&checkpoint)
            .unwrap_err()
            .contains("mixer kind is unsupported"));
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn unsupported_mixer_discriminators_are_rejected_and_unrelated_migrations_remain() {
        let checkpoint = temporary_path("unsupported-mixer.json");

        let model = recurrent_test_model();
        let mut top_level: Value =
            serde_json::from_slice(&encode_checkpoint(&model).unwrap()).unwrap();
        top_level["version"] = json!(19);
        top_level["recurrent"]["mixer_kind"] = json!("mamba_1_selective_ssm");
        top_level["recurrent"]["mamba"] = json!({"input_projection": [0.0]});
        std::fs::write(&checkpoint, serde_json::to_vec(&top_level).unwrap()).unwrap();
        assert!(load_checkpoint(&checkpoint)
            .unwrap_err()
            .contains("mixer kind is unsupported"));

        let mut stacked = recurrent_test_model();
        let composition = RecurrentCompositionConfig {
            embedding_dim: 3,
            hidden_dim: 3,
            readout_rank: stacked.rank,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn, RunnableMixerKind::StateMatrix],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: false,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,
            adapter_order: Vec::new(),
        };
        stacked.recurrent = Some(initialize_recurrent_mixer_with_composition(
            stacked.seed,
            stacked.vocabulary.len(),
            &composition,
        ));
        let mut nested: Value =
            serde_json::from_slice(&encode_checkpoint(&stacked).unwrap()).unwrap();
        nested["recurrent"]["additional_layers"][0]["mixer_kind"] = json!("mamba_1_selective_ssm");
        std::fs::write(&checkpoint, serde_json::to_vec(&nested).unwrap()).unwrap();
        assert!(load_checkpoint(&checkpoint).is_err());

        let mut v29 =
            serde_json::from_slice::<Value>(&encode_checkpoint(&stacked).unwrap()).unwrap();
        v29["version"] = json!(29);
        std::fs::write(&checkpoint, serde_json::to_vec(&v29).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), stacked);

        let simple = recurrent_test_model();
        let current: Value = serde_json::from_slice(&encode_checkpoint(&simple).unwrap()).unwrap();
        let mut v6 = current.clone();
        v6["version"] = json!(6);
        v6["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("additional_layers");
        std::fs::write(&checkpoint, serde_json::to_vec(&v6).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), simple);

        let mut v7 = current;
        v7["version"] = json!(7);
        std::fs::write(&checkpoint, serde_json::to_vec(&v7).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), simple);
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn checkpoint_round_trips_and_rejects_unknown_formats() {
        let source = temporary_path("source.txt");
        let checkpoint = temporary_path("model.json");
        let corpus = "tiny corpus seed weight language model ".repeat(30);
        std::fs::write(&source, corpus).unwrap();
        let report = train_corpus_file(&source, 3, 7, 0.05, 4, |_| {}).unwrap();
        save_checkpoint(&checkpoint, &report.model).unwrap();
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, report.model);
        assert_eq!(loaded.context_length, 4);
        let predictions = predict_next_character(&loaded, "s", usize::MAX).unwrap();
        assert_eq!(predictions.len(), loaded.vocabulary.len());
        assert!(
            (predictions
                .iter()
                .map(|(_, probability)| probability)
                .sum::<f32>()
                - 1.0)
                .abs()
                < 1e-5
        );
        std::fs::write(&checkpoint, br#"{"format":"unexpected","version":1}"#).unwrap();
        assert!(load_checkpoint(&checkpoint)
            .unwrap_err()
            .contains("Unsupported"));
        let _ = std::fs::remove_file(source);
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn versioned_checkpoints_preserve_history_and_load_the_latest_snapshot() {
        let folder = temporary_path("versioned-pin-folder");
        std::fs::create_dir_all(&folder).unwrap();
        let base_path = folder.join("model-pin.json");
        let first_model = SeededContextModel {
            seed: 17,
            rank: 1,
            context_length: 1,
            context_buckets: 2,
            vocabulary: vec!["<unk>".to_string(), "a".to_string()],
            coefficients: vec![0.1, -0.2],
            bias: vec![0.0, 0.3],
            ttt_e2e: false,
            recurrent: None,
            media_projectors: None,
            tokenizer: None,
        };
        let second_model = SeededContextModel {
            seed: 29,
            coefficients: vec![0.7, 0.8],
            ..first_model.clone()
        };

        let first_path = save_versioned_checkpoint(&base_path, &first_model).unwrap();
        let first_bytes = std::fs::read(&first_path).unwrap();
        let second_path = save_versioned_checkpoint(&base_path, &second_model).unwrap();
        let (latest_path, latest_model) = load_latest_versioned_checkpoint(&base_path).unwrap();

        assert_eq!(first_path, base_path);
        assert_eq!(second_path, folder.join("model-pin.v2.json"));
        assert_eq!(std::fs::read(&first_path).unwrap(), first_bytes);
        assert_eq!(load_checkpoint(&first_path).unwrap(), first_model);
        assert_eq!(latest_path, second_path);
        assert_eq!(latest_model, second_model);

        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn procedural_generation_is_bounded_and_reproducible() {
        let path = temporary_path("generation.txt");
        std::fs::write(
            &path,
            "seeded procedural models learn character transitions. ".repeat(30),
        )
        .unwrap();
        let report = train_corpus_file(&path, 3, 0x5eed, 0.05, 4, |_| {}).unwrap();
        let first = generate_text(&report.model, "write code", 96, 0.8, 17).unwrap();
        let second = generate_text(&report.model, "write code", 96, 0.8, 17).unwrap();
        let _ = std::fs::remove_file(path);

        assert_eq!(first, second);
        assert_eq!(first.chars().count(), 96);
        assert!(generate_text(&report.model, "x", 4097, 0.8, 17).is_err());
        assert!(generate_text(&report.model, "x", 8, f32::NAN, 17).is_err());
    }

    #[test]
    fn progress_is_reported_once_per_epoch() {
        let path = temporary_path("progress.txt");
        std::fs::write(&path, "abcd efgh ijkl mnop qrst uvwx yz ".repeat(12)).unwrap();
        let mut progress = Vec::new();
        train_corpus_file(&path, 4, 9, 0.04, 4, |report| progress.push(report)).unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(progress.len(), 4);
        assert_eq!(progress.last().unwrap().epoch, 4);
    }

    #[test]
    fn cancellation_stops_between_epochs_and_preserves_an_unstarted_continuation() {
        let path = temporary_path("cancel.txt");
        std::fs::write(
            &path,
            "seed models learn compact weights and predict the next character. ".repeat(40),
        )
        .unwrap();
        let cancel_after_first_epoch = AtomicBool::new(false);
        let partial = train_corpus_file_cancellable(
            &path,
            5,
            0x5eed,
            0.05,
            4,
            &cancel_after_first_epoch,
            |progress| {
                if progress.epoch == 1 {
                    cancel_after_first_epoch.store(true, Ordering::Relaxed);
                }
            },
        )
        .unwrap();

        assert!(partial.cancelled);
        assert_eq!(partial.epochs_completed, 1);
        assert_eq!(partial.history.len(), 1);
        assert!(partial.final_train_loss < partial.initial_train_loss);

        let cancel_before_continuation = AtomicBool::new(true);
        let unchanged = continue_training_from_model_cancellable(
            &path,
            partial.model.clone(),
            3,
            0.05,
            &cancel_before_continuation,
            |_| panic!("no progress should be emitted before the first epoch"),
        )
        .unwrap();
        let _ = std::fs::remove_file(path);

        assert!(unchanged.cancelled);
        assert_eq!(unchanged.epochs_completed, 0);
        assert!(unchanged.history.is_empty());
        assert_eq!(unchanged.model, partial.model);
        assert_eq!(unchanged.initial_train_loss, unchanged.final_train_loss);
    }

    #[test]
    fn corpus_read_is_capped_and_reports_truncation_without_editing_source() {
        let path = temporary_path("bounded.txt");
        let source = vec![b'a'; MAX_CORPUS_BYTES + 17];
        std::fs::write(&path, &source).unwrap();
        let report = train_corpus_file(&path, 1, 11, 0.05, 4, |_| {}).unwrap();
        assert_eq!(report.source_bytes_read, MAX_CORPUS_BYTES);
        assert!(report.source_truncated);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), source.len() as u64);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn corpus_folder_ingestion_is_deterministic_and_skips_generated_trees() {
        let root = temporary_path("folder-source");
        let documentation = "documentation words train a small model. ".repeat(40);
        let code = "fn sample() { let value = 42; } ".repeat(40);
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::create_dir_all(root.join("node_modules/package")).unwrap();
        std::fs::write(root.join("docs/guide.md"), &documentation).unwrap();
        std::fs::write(root.join("src/main.rs"), &code).unwrap();
        std::fs::write(root.join("target/generated.rs"), "ignored generated output").unwrap();
        std::fs::write(
            root.join("node_modules/package/index.js"),
            "ignored dependency source",
        )
        .unwrap();

        let outside = temporary_path("outside.md");
        std::fs::write(&outside, "external linked data".repeat(10)).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("linked.md")).unwrap();

        let source = read_corpus_source(&root).unwrap();
        assert_eq!(
            source.bytes,
            format!("{documentation}\n{code}").into_bytes()
        );
        assert_eq!(source.files_read, 2);
        assert_eq!(source.directories_scanned, 3);
        assert!(!source.truncated);

        let report = train_corpus_file(&root, 1, 7, 0.05, 4, |_| {}).unwrap();
        assert_eq!(report.source_files_read, 2);
        assert_eq!(report.source_bytes_read, source.bytes.len());
        assert!(!report.source_truncated);

        std::fs::remove_dir_all(root).unwrap();
        std::fs::remove_file(outside).unwrap();
    }

    #[test]
    fn corpus_folder_ingestion_reports_file_and_byte_caps() {
        let exactly_at_limit = temporary_path("exactly-corpus-files");
        std::fs::create_dir_all(&exactly_at_limit).unwrap();
        for index in 0..MAX_CORPUS_FILES {
            std::fs::write(exactly_at_limit.join(format!("doc-{index:03}.md")), "text").unwrap();
        }
        let exact_limit = read_corpus_source(&exactly_at_limit).unwrap();
        assert_eq!(exact_limit.files_read, MAX_CORPUS_FILES);
        assert!(!exact_limit.truncated);
        std::fs::remove_dir_all(&exactly_at_limit).unwrap();

        let too_many = temporary_path("many-corpus-files");
        std::fs::create_dir_all(&too_many).unwrap();
        for index in 0..=MAX_CORPUS_FILES {
            std::fs::write(too_many.join(format!("doc-{index:03}.md")), "text").unwrap();
        }
        let file_limited = read_corpus_source(&too_many).unwrap();
        assert_eq!(file_limited.files_read, MAX_CORPUS_FILES);
        assert!(file_limited.truncated);
        std::fs::remove_dir_all(&too_many).unwrap();

        let too_large = temporary_path("large-corpus-folder");
        std::fs::create_dir_all(&too_large).unwrap();
        std::fs::write(too_large.join("a.md"), vec![b'a'; 600_000]).unwrap();
        std::fs::write(too_large.join("b.md"), vec![b'b'; 600_000]).unwrap();
        let byte_limited = read_corpus_source(&too_large).unwrap();
        assert_eq!(byte_limited.bytes.len(), MAX_CORPUS_BYTES);
        assert_eq!(byte_limited.files_read, 2);
        assert!(byte_limited.truncated);
        std::fs::remove_dir_all(&too_large).unwrap();
    }

    #[test]
    fn corpus_directory_entry_selection_is_independent_of_enumeration_order() {
        let root = temporary_path("directory-entry-order");
        std::fs::create_dir_all(&root).unwrap();
        for index in (0..MAX_CORPUS_ENTRIES_PER_DIRECTORY + 8).rev() {
            std::fs::write(root.join(format!("doc-{index:03}.md")), index.to_string()).unwrap();
        }
        let read_entries = || {
            std::fs::read_dir(&root)
                .unwrap()
                .map(|entry| entry.unwrap())
                .collect::<Vec<_>>()
        };
        let (forward, forward_truncated) =
            bounded_sorted_directory_entries(read_entries().into_iter().map(Ok));
        let (reverse, reverse_truncated) =
            bounded_sorted_directory_entries(read_entries().into_iter().rev().map(Ok));
        let names = |entries: Vec<fs::DirEntry>| {
            entries
                .into_iter()
                .map(|entry| entry.file_name())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(forward), names(reverse));
        assert!(forward_truncated && reverse_truncated);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn corpus_folder_ingestion_enforces_directory_and_depth_caps() {
        let too_many_directories = temporary_path("many-corpus-directories");
        std::fs::create_dir_all(&too_many_directories).unwrap();
        for index in 0..(MAX_CORPUS_DIRECTORIES + 8) {
            std::fs::create_dir_all(too_many_directories.join(format!("branch-{index:03}")))
                .unwrap();
        }
        let directory_limited = read_corpus_source(&too_many_directories).unwrap();
        assert_eq!(
            directory_limited.directories_scanned,
            MAX_CORPUS_DIRECTORIES
        );
        assert!(directory_limited.truncated);
        std::fs::remove_dir_all(&too_many_directories).unwrap();

        let too_deep = temporary_path("deep-corpus-folder");
        let mut leaf = too_deep.clone();
        for depth in 0..=MAX_CORPUS_DEPTH {
            leaf = leaf.join(format!("level-{depth}"));
        }
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::write(leaf.join("guide.md"), "deeply nested documentation").unwrap();
        let depth_limited = read_corpus_source(&too_deep).unwrap();
        assert_eq!(depth_limited.directories_scanned, MAX_CORPUS_DEPTH + 1);
        assert!(depth_limited.truncated);
        assert_eq!(depth_limited.files_read, 0);
        std::fs::remove_dir_all(too_deep).unwrap();
    }

    #[test]
    fn checkpoint_loaded_model_can_continue_training_without_reinitialization() {
        let source = temporary_path("continue.txt");
        let checkpoint = temporary_path("continue-model.json");
        std::fs::write(
            &source,
            "seed models learn compact weights and predict the next character. ".repeat(40),
        )
        .unwrap();
        let initial = train_corpus_file(&source, 4, 0x5eed, 0.05, 4, |_| {}).unwrap();
        assert!(!initial.continued_from_existing_model);
        save_checkpoint(&checkpoint, &initial.model).unwrap();
        let loaded = load_checkpoint(&checkpoint).unwrap();
        let continued =
            continue_training_from_model(&source, loaded.clone(), 4, 0.05, |_| {}).unwrap();

        assert!(continued.continued_from_existing_model);
        assert_eq!(continued.model.seed, loaded.seed);
        assert_eq!(continued.model.vocabulary, loaded.vocabulary);
        assert_eq!(continued.model.context_length, loaded.context_length);
        assert_eq!(continued.model.context_buckets, loaded.context_buckets);
        assert_eq!(continued.initial_train_loss, initial.final_train_loss);
        assert_ne!(continued.model.coefficients, loaded.coefficients);
        assert!(continued.final_train_loss < continued.initial_train_loss);
        save_checkpoint(&checkpoint, &continued.model).unwrap();
        assert_eq!(load_checkpoint(&checkpoint).unwrap(), continued.model);

        let _ = std::fs::remove_file(source);
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn contexts_with_the_same_final_character_have_distinct_predictions_and_remain_bounded() {
        let path = temporary_path("contexts.txt");
        std::fs::write(&path, "seedx weedz ".repeat(60)).unwrap();
        let report = train_corpus_file(&path, 8, 0x5eed, 0.08, 4, |_| {}).unwrap();

        let seed_ids = context_ids_from_text(&report.model, "seed");
        let weed_ids = context_ids_from_text(&report.model, "weed");
        assert_eq!(seed_ids.len(), 4);
        assert_eq!(weed_ids.len(), 4);
        assert_eq!(seed_ids.last(), weed_ids.last());
        assert_ne!(
            context_bucket(
                &seed_ids,
                report.model.context_length,
                report.model.context_buckets,
                report.model.vocabulary.len(),
            ),
            context_bucket(
                &weed_ids,
                report.model.context_length,
                report.model.context_buckets,
                report.model.vocabulary.len(),
            )
        );
        assert_eq!(
            context_ids_from_text(&report.model, "prefix-seed"),
            seed_ids,
            "Only the configured trailing context characters should be retained."
        );

        let seed_predictions = predict_next_character(&report.model, "seed", usize::MAX).unwrap();
        let weed_predictions = predict_next_character(&report.model, "weed", usize::MAX).unwrap();
        for predictions in [&seed_predictions, &weed_predictions] {
            assert!(
                (predictions
                    .iter()
                    .map(|(_, probability)| probability)
                    .sum::<f32>()
                    - 1.0)
                    .abs()
                    < 1e-5
            );
        }
        assert_ne!(seed_predictions, weed_predictions);
        assert!(train_corpus_file(&path, 1, 1, 0.05, 0, |_| {})
            .unwrap_err()
            .contains("context length"));
        assert!(
            train_corpus_file(&path, 1, 1, 0.05, MAX_CONTEXT_LENGTH + 1, |_| {})
                .unwrap_err()
                .contains("context length")
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn token_training_preserves_code_case_punctuation_and_uses_long_token_context() {
        let path = temporary_path("token-code-corpus.rs");
        let code = "fn parseValue(input: &str) -> Result<(), Error> {\n    let Count = 42;\n    Ok(())\n}\n";
        std::fs::write(&path, code.repeat(24)).unwrap();
        let cancellation = AtomicBool::new(false);
        let config = TokenTrainingConfig {
            epochs: 2,
            seed: 0x5eed_c0de,
            learning_rate: 0.03,
            context_length: 32,
            vocabulary_size: 64,
            min_pair_frequency: 2,
        };
        let mut updates = Vec::new();
        let report =
            train_tokenized_corpus_file_cancellable(&path, config, &cancellation, |update| {
                updates.push(update)
            })
            .unwrap();
        assert_eq!(
            report
                .model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights,
            0,
            "the legacy token-training API must keep dense projections as its default"
        );
        let _ = std::fs::remove_file(path);

        let tokenizer = report.model.tokenizer.as_ref().expect("BPE tokenizer");
        assert_eq!(report.model.vocabulary.as_slice(), tokenizer.vocabulary());
        assert_eq!(report.model.context_length, 32);
        assert!(report
            .model
            .architecture_label()
            .contains("BPE token embedding"));
        assert_eq!(tokenizer.decode(&tokenizer.encode(code)), code);
        assert_ne!(
            context_ids_from_text(&report.model, "parseValue"),
            context_ids_from_text(&report.model, "parsevalue"),
            "BPE context encoding must retain code casing."
        );
        assert_eq!(updates.len(), 2);
        assert_eq!(report.epochs_completed, 2);
        assert!(report.training_examples > 1);
        assert!(report.validation_examples > 0);
        assert!(report.test_examples > 0);
        assert!(report.final_train_loss.is_finite());
        assert!(report.final_validation_loss.is_finite());
        assert!(report.final_test_loss.is_finite());
        assert!(predict_next_token(&report.model, "fn parseValue", 4).is_ok());
        assert!(predict_next_character(&report.model, "fn parseValue", 4).is_err());
        let generated = generate_text(&report.model, "fn parseValue", 24, 0.8, 7).unwrap();
        assert!(generated.chars().count() <= 24);
    }

    #[test]
    fn token_checkpoints_round_trip_and_v31_character_checkpoints_remain_loadable() {
        let source = temporary_path("token-checkpoint-corpus.rs");
        let checkpoint = temporary_path("token-model-v32.json");
        let corpus = "fn parseValue(input: &str) -> Result<(), Error> { let Count = 42; Ok(()) }\n"
            .repeat(20);
        std::fs::write(&source, &corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let trained = train_tokenized_corpus_file_with_projection_mode_cancellable(
            &source,
            TokenTrainingConfig {
                epochs: 1,
                seed: 0x5eed,
                learning_rate: 0.04,
                context_length: 24,
                vocabulary_size: 48,
                min_pair_frequency: 2,
            },
            TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
            &cancellation,
            |_| {},
        )
        .unwrap();
        let invalid_projection = train_tokenized_corpus_file_with_projection_mode_cancellable(
            &source,
            TokenTrainingConfig {
                epochs: 1,
                seed: 0x5eed,
                learning_rate: 0.04,
                context_length: 24,
                vocabulary_size: 48,
                min_pair_frequency: 2,
            },
            TanhRnnProjectionMode::SeededLowRankResidual {
                residual_rank: MAX_RUNNABLE_HIDDEN_DIM + 1,
            },
            &cancellation,
            |_| {},
        )
        .unwrap_err();
        assert!(invalid_projection.contains("residual rank"));
        let storage = trained.model.seed_weight_storage_profile();
        assert!(storage.generated_tanh_rnn_projection_weights > 0);
        assert!(
            storage.tanh_rnn_projection_compact_payload_bytes
                < storage.tanh_rnn_projection_dense_f32_equivalent_bytes
        );
        save_checkpoint(&checkpoint, &trained.model).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(
            payload["recurrent"]["seeded_tanh_projection"]["residual_rank"],
            1
        );
        assert!(payload["tokenizer"]["vocabulary"].is_array());
        assert!(payload["tokenizer"]["merges"].is_array());
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, trained.model);
        assert_eq!(
            predict_next_token(&loaded, "parseValue", 8).unwrap(),
            predict_next_token(&trained.model, "parseValue", 8).unwrap()
        );
        let standard_predictions = predict_next_token(&loaded, "parseValue", 8).unwrap();
        assert_eq!(
            standard_predictions,
            predict_next_token_with_on_demand_tanh_rnn_projections(
                &loaded,
                "parseValue",
                8,
            )
            .unwrap(),
            "on-demand seeded reconstruction must preserve BPE next-token rankings and probabilities"
        );
        let cache_payload_bytes = loaded
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;
        assert_eq!(
            cache_payload_bytes,
            RecurrentTanhRnnInferenceCache::from_model(&loaded)
                .unwrap()
                .f32_payload_bytes()
        );
        let cached_by_budget = predict_next_token_with_tanh_rnn_projection_cache_budget(
            &loaded,
            "parseValue",
            8,
            cache_payload_bytes,
        )
        .unwrap();
        assert_eq!(cached_by_budget.predictions, standard_predictions);
        assert_eq!(
            cached_by_budget.strategy,
            TanhRnnProjectionGenerationStrategy::Cached
        );
        assert_eq!(
            cached_by_budget.estimated_cached_projection_f32_bytes,
            cache_payload_bytes
        );
        assert_eq!(
            cached_by_budget.projection_cache_budget_bytes,
            cache_payload_bytes
        );
        assert_eq!(
            cached_by_budget.selected_projection_cache_f32_bytes,
            cache_payload_bytes
        );
        assert_eq!(cached_by_budget.cached_projection_layers, 1);
        assert_eq!(cached_by_budget.cached_projection_layer_indices, vec![0]);
        assert_eq!(
            cached_by_budget.estimated_projection_reconstruction_work_units_per_step,
            cached_by_budget.estimated_projection_reconstruction_work_units_avoided_per_step
        );
        let on_demand_budget_bytes = cache_payload_bytes.saturating_sub(1);
        let on_demand_by_budget = predict_next_token_with_tanh_rnn_projection_cache_budget(
            &loaded,
            "parseValue",
            8,
            on_demand_budget_bytes,
        )
        .unwrap();
        assert_eq!(on_demand_by_budget.predictions, standard_predictions);
        assert_eq!(
            on_demand_by_budget.strategy,
            TanhRnnProjectionGenerationStrategy::OnDemand
        );
        assert_eq!(
            on_demand_by_budget.estimated_cached_projection_f32_bytes,
            cache_payload_bytes
        );
        assert_eq!(
            on_demand_by_budget.projection_cache_budget_bytes,
            on_demand_budget_bytes
        );
        assert_eq!(on_demand_by_budget.selected_projection_cache_f32_bytes, 0);
        assert_eq!(on_demand_by_budget.cached_projection_layers, 0);
        assert!(on_demand_by_budget
            .cached_projection_layer_indices
            .is_empty());
        assert!(on_demand_by_budget.estimated_projection_reconstruction_work_units_per_step > 0);
        assert_eq!(
            on_demand_by_budget.estimated_projection_reconstruction_work_units_avoided_per_step,
            0
        );
        let mut stacked_loaded = loaded.clone();
        let stacked_template =
            stacked_tanh_test_model(TanhRnnProjectionMode::SeededLowRankResidual {
                residual_rank: 1,
            });
        stacked_loaded
            .recurrent
            .as_mut()
            .unwrap()
            .additional_layers
            .push(
                stacked_template
                    .recurrent
                    .as_ref()
                    .unwrap()
                    .additional_layers[0]
                    .clone(),
            );
        validate_model(&stacked_loaded).unwrap();
        let stacked_mixer = stacked_loaded.recurrent.as_ref().unwrap();
        let first_layer_cache_bytes = stacked_mixer
            .hidden_dim
            .saturating_mul(stacked_mixer.embedding_dim)
            .saturating_add(
                stacked_mixer
                    .hidden_dim
                    .saturating_mul(stacked_mixer.hidden_dim),
            )
            .saturating_mul(std::mem::size_of::<f32>());
        let stacked_standard = predict_next_token(&stacked_loaded, "parseValue", 8).unwrap();
        let stacked_partial = predict_next_token_with_tanh_rnn_projection_cache_budget(
            &stacked_loaded,
            "parseValue",
            8,
            first_layer_cache_bytes,
        )
        .unwrap();
        assert_eq!(stacked_partial.predictions, stacked_standard);
        assert_eq!(
            stacked_partial.strategy,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
        );
        assert_eq!(
            stacked_partial.selected_projection_cache_f32_bytes,
            first_layer_cache_bytes
        );
        assert_eq!(stacked_partial.cached_projection_layers, 1);
        assert_eq!(stacked_partial.cached_projection_layer_indices, vec![0]);
        let second_layer_cache_bytes = stacked_mixer
            .hidden_dim
            .saturating_mul(stacked_mixer.hidden_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        assert!(first_layer_cache_bytes < second_layer_cache_bytes);
        let stacked_prioritized_partial = predict_next_token_with_tanh_rnn_projection_cache_budget(
            &stacked_loaded,
            "parseValue",
            8,
            second_layer_cache_bytes,
        )
        .unwrap();
        assert_eq!(stacked_prioritized_partial.predictions, stacked_standard);
        assert_eq!(
            stacked_prioritized_partial.strategy,
            TanhRnnProjectionGenerationStrategy::PartiallyCached
        );
        assert_eq!(
            stacked_prioritized_partial.selected_projection_cache_f32_bytes,
            second_layer_cache_bytes
        );
        assert_eq!(stacked_prioritized_partial.cached_projection_layers, 1);
        assert_eq!(
            stacked_prioritized_partial.cached_projection_layer_indices,
            vec![1]
        );
        assert_eq!(
            stacked_prioritized_partial
                .estimated_projection_reconstruction_work_units_avoided_per_step,
            second_layer_cache_bytes / std::mem::size_of::<f32>() * 2
        );
        let mut dense_only = loaded.clone();
        assert!(materialize_tanh_rnn_projections(&mut dense_only) > 0);
        assert!(predict_next_token_with_on_demand_tanh_rnn_projections(
            &dense_only,
            "parseValue",
            8,
        )
        .is_err());
        assert!(predict_next_token_with_tanh_rnn_projection_cache_budget(
            &dense_only,
            "parseValue",
            8,
            0,
        )
        .is_err());
        let mut ttt_compact = loaded.clone();
        ttt_compact.ttt_e2e = true;
        assert!(predict_next_token_with_on_demand_tanh_rnn_projections(
            &ttt_compact,
            "parseValue",
            8,
        )
        .is_err());
        assert!(predict_next_token_with_tanh_rnn_projection_cache_budget(
            &ttt_compact,
            "parseValue",
            8,
            0,
        )
        .is_err());
        assert!(predict_next_token_with_on_demand_tanh_rnn_projections(
            &recurrent_test_model(),
            "parseValue",
            8,
        )
        .is_err());
        assert!(predict_next_token_with_tanh_rnn_projection_cache_budget(
            &recurrent_test_model(),
            "parseValue",
            8,
            0,
        )
        .is_err());

        let continued = continue_tokenized_training_from_model_cancellable(
            &source,
            loaded.clone(),
            1,
            0.03,
            &cancellation,
            |_| {},
        )
        .unwrap();
        assert!(continued.continued_from_existing_model);
        assert_eq!(continued.tokenizer_training_characters, 0);
        assert_eq!(continued.model.tokenizer, loaded.tokenizer);
        let loaded_projection = loaded
            .recurrent
            .as_ref()
            .unwrap()
            .seeded_tanh_projection
            .as_ref()
            .unwrap();
        let continued_projection = continued
            .model
            .recurrent
            .as_ref()
            .unwrap()
            .seeded_tanh_projection
            .as_ref()
            .unwrap();
        assert_eq!(continued_projection.seed, loaded_projection.seed);
        assert_eq!(
            continued_projection.residual_rank,
            loaded_projection.residual_rank
        );
        assert_ne!(continued.model.recurrent, loaded.recurrent);

        let character_path = temporary_path("legacy-v31-character.json");
        let character = train_corpus_file(&source, 1, 17, 0.05, 4, |_| {})
            .unwrap()
            .model;
        let mut legacy_v31: Value =
            serde_json::from_slice(&encode_checkpoint(&character).unwrap()).unwrap();
        legacy_v31["version"] = json!(31);
        legacy_v31.as_object_mut().unwrap().remove("tokenizer");
        std::fs::write(&character_path, serde_json::to_vec(&legacy_v31).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&character_path).unwrap(), character);

        let _ = std::fs::remove_file(source);
        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(character_path);
    }

    #[test]
    fn supervised_response_examples_target_only_assistant_tokens() {
        let prompt = "1122334455667788";
        let response = "abcdefghabcdefgh";
        let conversations = vec![SupervisedConversation {
            assistant_turns: vec![PromptResponsePair {
                prompt: prompt.to_string(),
                response: response.to_string(),
            }],
            tokenizer_text: format!("{prompt}\n{response}"),
        }];
        let tokenizer = BpeTokenizer::train(&conversations[0].tokenizer_text, 48, 1).unwrap();
        let response_ids = tokenizer.encode(response);
        let (examples, response_tokens, assistant_turns) = supervised_response_examples(
            &conversations,
            &tokenizer,
            8,
            0,
            1,
            CONTEXT_BUCKET_COUNT,
            tokenizer.vocabulary().len(),
        )
        .unwrap();

        assert_eq!(response_tokens, response_ids.len());
        assert_eq!(assistant_turns, 1);
        assert_eq!(
            examples
                .iter()
                .map(|example| example.target)
                .collect::<Vec<_>>(),
            response_ids,
            "prompt tokens must condition the model but never become supervised targets"
        );
        assert_eq!(
            examples[0].context_ids,
            tokenizer.encode_suffix(prompt, 8),
            "the first assistant target must be conditioned only on the prompt"
        );
        let mut expected_last_context = tokenizer.encode_suffix(prompt, 8);
        expected_last_context.extend_from_slice(&response_ids[..response_ids.len() - 1]);
        expected_last_context = expected_last_context
            .into_iter()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        assert_eq!(
            examples.last().unwrap().context_ids,
            expected_last_context,
            "later response tokens condition on prompt plus prior response tokens"
        );
    }

    #[test]
    fn supervised_role_messages_mask_non_assistant_turns() {
        let conversation = parse_supervised_conversation(
            &json!({
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "First question?"},
                    {"role": "assistant", "content": "First answer."},
                    {"role": "user", "content": "Follow-up?"},
                    {"role": "assistant", "content": "Second answer."}
                ]
            }),
            1,
        )
        .unwrap();

        assert_eq!(conversation.assistant_turns.len(), 2);
        assert!(conversation.assistant_turns[0]
            .prompt
            .contains("user: First question?\nassistant: "));
        assert_eq!(conversation.assistant_turns[0].response, "First answer.");
        assert!(conversation.assistant_turns[1]
            .prompt
            .contains("assistant: First answer.\nuser: Follow-up?\nassistant: "));
        assert_eq!(conversation.assistant_turns[1].response, "Second answer.");

        let tokenizer = BpeTokenizer::train(&conversation.tokenizer_text, 48, 1).unwrap();
        let expected_targets = conversation
            .assistant_turns
            .iter()
            .flat_map(|turn| tokenizer.encode(&turn.response))
            .collect::<Vec<_>>();
        let (examples, response_tokens, assistant_turns) = supervised_response_examples(
            std::slice::from_ref(&conversation),
            &tokenizer,
            64,
            0,
            1,
            CONTEXT_BUCKET_COUNT,
            tokenizer.vocabulary().len(),
        )
        .unwrap();
        assert_eq!(assistant_turns, 2);
        assert_eq!(response_tokens, expected_targets.len());
        assert_eq!(
            examples
                .iter()
                .map(|example| example.target)
                .collect::<Vec<_>>(),
            expected_targets,
            "system and user text must remain context-only in role-message training"
        );
    }

    #[test]
    fn supervised_jsonl_splits_by_conversation_and_fits_tokenizer_on_training_only() {
        let path = temporary_path("supervised-conversation.jsonl");
        let mut records = Vec::new();
        for index in 0..20 {
            let held_out_marker = if index >= 14 { " ☃" } else { "" };
            records.push(serde_json::to_string(&json!({
                "prompt": format!("Question {index}: explain the unique bounded example{held_out_marker}"),
                "response": format!("Answer {index}: preserve the exact tokens{held_out_marker}")
            }))
            .unwrap());
        }
        std::fs::write(&path, records.join("\n")).unwrap();
        let cancellation = AtomicBool::new(false);
        let config = TokenTrainingConfig {
            epochs: 1,
            seed: 0x5eed_51f7,
            learning_rate: 0.03,
            context_length: 16,
            vocabulary_size: 48,
            min_pair_frequency: 1,
        };
        let dense_report =
            train_supervised_token_jsonl_cancellable(&path, config, &cancellation, |_| {}).unwrap();
        assert_eq!(
            dense_report
                .model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights,
            0,
            "the standard supervised API must keep dense projections by default"
        );
        let report = train_supervised_token_jsonl_with_projection_mode_cancellable(
            &path,
            config,
            TanhRnnProjectionMode::SeededLowRankResidual { residual_rank: 1 },
            &cancellation,
            |_| {},
        )
        .unwrap();
        let generation_evaluation = evaluate_supervised_token_generation_on_test_tail(
            &path,
            &report.model,
            16,
            0.8,
            0x51eed,
        )
        .unwrap();
        assert!(generation_evaluation
            .source_label
            .contains("supervised-conversation"));
        assert_eq!(generation_evaluation.model_seed, report.model.seed);
        assert_eq!(generation_evaluation.input_conversations, 20);
        assert_eq!(generation_evaluation.test_conversations, 3);
        assert_eq!(generation_evaluation.available_test_assistant_turns, 3);
        assert_eq!(generation_evaluation.evaluated_assistant_turns, 3);
        assert!(!generation_evaluation.sampled_test_turns);
        assert_eq!(generation_evaluation.cases[0].conversation_index, 18);
        assert_eq!(generation_evaluation.cases[2].conversation_index, 20);
        assert!(generation_evaluation
            .trimmed_exact_match_percent
            .is_finite());
        assert!(generation_evaluation
            .cases
            .iter()
            .all(|case| case.whitespace_token_f1_percent.is_finite()));
        for case in &generation_evaluation.cases {
            let conversation_index = case.conversation_index - 1;
            let assistant_turn_index = case.assistant_turn_index - 1;
            let case_seed =
                0x51eed ^ mix64(((conversation_index as u64) << 32) | assistant_turn_index as u64);
            assert_eq!(
                case.generated_response,
                generate_text(&report.model, &case.prompt, 16, 0.8, case_seed).unwrap(),
                "shared-cache evaluation must preserve each standalone deterministic decode"
            );
        }
        assert!((whitespace_token_overlap_f1_percent("a a b", "a b b") - 66.66667).abs() < 0.01);
        assert_eq!(
            generation_evaluation,
            evaluate_supervised_token_generation_on_test_tail(
                &path,
                &report.model,
                16,
                0.8,
                0x51eed,
            )
            .unwrap(),
            "same model, held-out prompts, temperature, and sampling seed must reproduce outputs"
        );
        assert!(evaluate_supervised_token_generation_on_test_tail(
            &path,
            &report.model,
            0,
            0.8,
            0x51eed,
        )
        .is_err());
        assert!(evaluate_supervised_token_generation_on_test_tail(
            &path,
            &report.model,
            MAX_SUPERVISED_GENERATION_EVALUATION_CHARS + 1,
            0.8,
            0x51eed,
        )
        .unwrap_err()
        .contains("capped at"));

        let tokenizer = (*report.model.tokenizer.as_ref().unwrap()).clone();
        let continued = continue_supervised_token_jsonl_from_model_cancellable(
            &path,
            report.model.clone(),
            1,
            0.02,
            &cancellation,
            |_| {},
        )
        .unwrap();
        assert!(continued.continued_from_existing_model);
        assert_eq!(continued.tokenizer_training_characters, 0);
        assert_eq!(continued.model.tokenizer.as_ref(), Some(&tokenizer));
        assert_eq!(continued.model.context_length, report.model.context_length);
        assert_eq!(continued.model.seed, report.model.seed);
        let original_projection = report
            .model
            .recurrent
            .as_ref()
            .unwrap()
            .seeded_tanh_projection
            .as_ref()
            .unwrap();
        let continued_projection = continued
            .model
            .recurrent
            .as_ref()
            .unwrap()
            .seeded_tanh_projection
            .as_ref()
            .unwrap();
        assert_eq!(continued_projection.seed, original_projection.seed);
        assert_eq!(
            continued_projection.residual_rank,
            original_projection.residual_rank
        );

        let character_model = SeededContextModel {
            seed: 1,
            rank: 1,
            context_length: 1,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            tokenizer: None,
            coefficients: vec![0.0, 0.0],
            bias: vec![0.0; 3],
            ttt_e2e: false,
            recurrent: None,
            media_projectors: None,
        };
        assert!(continue_supervised_token_jsonl_from_model_cancellable(
            &path,
            character_model,
            1,
            0.02,
            &cancellation,
            |_| {},
        )
        .unwrap_err()
        .contains("requires a recurrent checkpoint with its BPE tokenizer"));
        let _ = std::fs::remove_file(&path);

        let tokenizer = report.model.tokenizer.as_ref().unwrap();
        assert_eq!(report.training_conversations, 14);
        assert_eq!(report.validation_conversations, 3);
        assert_eq!(report.test_conversations, 3);
        assert_eq!(report.training_assistant_turns, 14);
        assert_eq!(report.validation_assistant_turns, 3);
        assert_eq!(report.test_assistant_turns, 3);
        assert!(report.training_response_tokens > 0);
        assert!(report.training_examples <= report.training_response_tokens);
        assert!(report.validation_examples > 0);
        assert!(report.test_examples > 0);
        assert!(report.tokenizer_training_characters >= 80);
        let storage = report.model.seed_weight_storage_profile();
        assert!(storage.generated_tanh_rnn_projection_weights > 0);
        assert!(
            storage.tanh_rnn_projection_compact_payload_bytes
                < storage.tanh_rnn_projection_dense_f32_equivalent_bytes
        );
        assert_eq!(tokenizer.encode("☃"), vec![0]);
        assert!(report.final_train_loss.is_finite());
        assert!(report.final_validation_loss.is_finite());
        assert!(report.final_test_loss.is_finite());
    }

    #[test]
    fn supervised_jsonl_rejects_duplicate_prompts_and_invalid_roles() {
        let path = temporary_path("supervised-invalid.jsonl");
        let duplicate = (0..10)
            .map(|index| {
                let prompt = if index < 2 {
                    "same prompt".to_string()
                } else {
                    format!("prompt {index}")
                };
                serde_json::to_string(&json!({
                    "prompt": prompt,
                    "response": format!("response {index}")
                }))
                .unwrap()
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, duplicate).unwrap();
        assert!(read_supervised_jsonl(&path)
            .unwrap_err()
            .contains("Duplicate supervised prompt"));

        std::fs::write(
            &path,
            serde_json::to_vec(&json!({
                "messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "tool", "content": "untrusted tool output"},
                    {"role": "assistant", "content": "Answer"}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(parse_supervised_conversation(
            &serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap(),
            1
        )
        .unwrap_err()
        .contains("Unsupported role"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn version_one_bigram_checkpoints_migrate_to_one_character_context() {
        let checkpoint = temporary_path("legacy-v1.json");
        let legacy = json!({
            "format": "synthexis-keimkern-seeded-bigram",
            "version": 1,
            "seed": 17,
            "rank": 2,
            "vocabulary": ["<unk>", "a", "b"],
            "coefficients": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "bias": [0.0, 0.1, 0.2]
        });
        std::fs::write(&checkpoint, serde_json::to_vec(&legacy).unwrap()).unwrap();

        let migrated = load_checkpoint(&checkpoint).unwrap();
        let _ = std::fs::remove_file(checkpoint);
        assert_eq!(migrated.context_length, 1);
        assert_eq!(migrated.context_buckets, migrated.vocabulary.len());
        assert_eq!(migrated.coefficients, vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5]);
        assert!(predict_next_character(&migrated, "a", 3).is_ok());
    }

    #[test]
    fn version_two_context_checkpoints_load_without_a_recurrent_mixer() {
        let checkpoint = temporary_path("legacy-v2.json");
        let legacy = json!({
            "format": "synthexis-keimkern-seeded-context",
            "version": 2,
            "seed": 17,
            "rank": 2,
            "context_length": 3,
            "context_buckets": 3,
            "vocabulary": ["<unk>", "a", "b"],
            "coefficients": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "bias": [0.0, 0.1, 0.2]
        });
        std::fs::write(&checkpoint, serde_json::to_vec(&legacy).unwrap()).unwrap();

        let migrated = load_checkpoint(&checkpoint).unwrap();
        let _ = std::fs::remove_file(checkpoint);
        assert_eq!(migrated.context_length, 3);
        assert_eq!(migrated.context_buckets, 3);
        assert!(migrated.recurrent.is_none());
        assert_eq!(
            migrated.architecture_label(),
            "hashed-context character model + seed-generated ternary readout"
        );
    }

    #[test]
    fn moslora_v13_checkpoint_round_trips_and_v11_without_moslora_still_loads() {
        let checkpoint = temporary_path("moslora-v13.json");
        let mut model = moslora_test_model();
        model.ttt_e2e = true;
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["moslora_adapter"]["rank"], 2);
        assert_eq!(payload["recurrent"]["moslora_adapter"]["alpha"], 4);
        assert_eq!(
            payload["recurrent"]["moslora_adapter"]["mixer"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, model);
        assert_eq!(
            predict_next_character(&loaded, "aba", 3).unwrap(),
            predict_next_character(&model, "aba", 3).unwrap(),
            "inference after loading must preserve MoSLoRA and TTT behavior"
        );
        let _ = std::fs::remove_file(&checkpoint);

        let legacy_v12_path = temporary_path("moslora-v12-single.json");
        let mut legacy_v12 = payload.clone();
        legacy_v12["version"] = json!(12);
        legacy_v12["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("adapter_order");
        std::fs::write(&legacy_v12_path, serde_json::to_vec(&legacy_v12).unwrap()).unwrap();
        let loaded_v12 = load_checkpoint(&legacy_v12_path).unwrap();
        assert_eq!(loaded_v12, model);
        assert_eq!(
            loaded_v12.recurrent.as_ref().unwrap().adapter_order,
            vec![PostStackAdapterKind::MosLora]
        );
        let _ = std::fs::remove_file(legacy_v12_path);

        let legacy_path = temporary_path("legacy-v11-no-moslora.json");
        let legacy_model = recurrent_test_model();
        let mut legacy_payload: Value =
            serde_json::from_slice(&encode_checkpoint(&legacy_model).unwrap()).unwrap();
        legacy_payload["version"] = json!(11);
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("moslora_adapter");
        std::fs::write(&legacy_path, serde_json::to_vec(&legacy_payload).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&legacy_path).unwrap(), legacy_model);
        let _ = std::fs::remove_file(legacy_path);
    }

    #[test]
    fn sulora_current_checkpoint_round_trips_and_v18_payloads_remain_loadable() {
        let checkpoint = temporary_path("sulora-v27.json");
        let mut model = sulora_test_model();
        model.ttt_e2e = true;
        let example = RecurrentExample {
            context_ids: vec![1, 2, 1],
            context_bucket: context_bucket(&[1, 2, 1], 3, 2, 3),
            target: 1,
        };
        for _ in 0..4 {
            train_recurrent_one(&mut model, &example, 0.03);
        }
        save_checkpoint(&checkpoint, &model).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(payload["recurrent"]["sulora_adapter"]["rank"], 2);
        assert_eq!(payload["recurrent"]["sulora_adapter"]["expert_count"], 4);
        assert_eq!(payload["recurrent"]["sulora_adapter"]["alpha"], 4);
        assert_eq!(payload["recurrent"]["adapter_order"][0], "sulora");
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, model);
        assert_eq!(
            predict_next_character(&loaded, "aba", 3).unwrap(),
            predict_next_character(&model, "aba", 3).unwrap(),
            "inference after loading must preserve SuLoRA and TTT configuration"
        );
        let malformed_path = temporary_path("sulora-v27-missing-position.json");
        let mut malformed_payload = payload.clone();
        malformed_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("sulora_stack_position");
        std::fs::write(
            &malformed_path,
            serde_json::to_vec(&malformed_payload).unwrap(),
        )
        .unwrap();
        assert!(load_checkpoint(&malformed_path).is_err());
        let _ = std::fs::remove_file(malformed_path);
        let _ = std::fs::remove_file(&checkpoint);

        let legacy_path = temporary_path("legacy-v18-without-sulora.json");
        let legacy_model = recurrent_test_model();
        let mut legacy_payload: Value =
            serde_json::from_slice(&encode_checkpoint(&legacy_model).unwrap()).unwrap();
        legacy_payload["version"] = json!(18);
        legacy_payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("sulora_adapter");
        std::fs::write(&legacy_path, serde_json::to_vec(&legacy_payload).unwrap()).unwrap();
        assert_eq!(load_checkpoint(&legacy_path).unwrap(), legacy_model);
        let _ = std::fs::remove_file(legacy_path);
    }

    #[test]
    fn schema_v26_sulora_loads_with_historical_terminal_adapter_behavior() {
        let checkpoint = temporary_path("sulora-v26-terminal.json");
        let model = sulora_test_model();
        let mut payload: Value =
            serde_json::from_slice(&encode_checkpoint(&model).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        payload["version"] = json!(26);
        payload["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("sulora_stack_position");
        std::fs::write(&checkpoint, serde_json::to_vec(&payload).unwrap()).unwrap();

        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, model);
        let mixer = loaded.recurrent.as_ref().unwrap();
        assert_eq!(mixer.sulora_stack_position, None);
        let example = RecurrentExample {
            context_ids: vec![1, 2],
            context_bucket: context_bucket(&[1, 2], 3, 2, 3),
            target: 0,
        };
        let forward = recurrent_forward(&loaded, &example);
        assert!(forward.sulora_stack_cache.is_none());
        assert!(forward
            .adapter_caches
            .iter()
            .any(|cache| matches!(cache, PostStackForwardCache::SuLora { .. })));
        let _ = std::fs::remove_file(checkpoint);
    }

    #[test]
    fn rosa_training_v13_checkpoint_inference_and_v10_compatibility() {
        let corpus_path = temporary_path("rosa-training.txt");
        let checkpoint = temporary_path("rosa-v13.json");
        let legacy_checkpoint = temporary_path("rosa-v10.json");
        let legacy_v11_checkpoint = temporary_path("rosa-v11.json");
        let legacy_v20_checkpoint = temporary_path("rosa-v20.json");
        let legacy_v25_checkpoint = temporary_path("rosa-v25-legacy-adapter.json");
        let corpus = "a bounded ROSA adapter learns after recurrent layers. ".repeat(24);
        std::fs::write(&corpus_path, corpus).unwrap();
        let cancellation = AtomicBool::new(false);
        let architecture = RecurrentArchitectureConfig {
            embedding_dim: 4,
            hidden_dim: 4,
            readout_rank: 2,
            mixer_kind: RunnableMixerKind::TanhRnn,
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            rosa_adapter: true,
            rosa_input_gradient_tau_micros: 2_500,
        };
        let trained = run_two_phase_pretraining_with_architecture_cancellable(
            &corpus_path,
            TwoPhaseTrainingConfig {
                seed: 0x5eed_105a,
                warmup_epochs: 2,
                context_length: 4,
                learning_rate: 0.05,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            architecture,
            &cancellation,
            |_| {},
        )
        .unwrap()
        .warmup
        .model;
        let mixer = trained.recurrent.as_ref().unwrap();
        let adapter = mixer.rosa_adapter.as_ref().unwrap();
        assert_eq!(adapter.input_gradient_tau_micros, 2_500);
        assert_ne!(
            (
                adapter.embedding_zero.clone(),
                adapter.embedding_one.clone()
            ),
            (vec![-1.0e-5; 4], vec![1.0e-5; 4])
        );
        assert!(trained
            .architecture_label()
            .contains("bounded ROSA-inspired 1-bit suffix-automaton residual adapter"));
        assert!(!trained.architecture_label().contains("Subspace-LoRA"));

        let context_ids = vec![1, 2, 3, 1];
        let example = RecurrentExample {
            context_bucket: context_bucket(
                &context_ids,
                trained.context_length,
                trained.context_buckets,
                trained.vocabulary.len(),
            ),
            context_ids,
            target: 2,
        };
        let forward = recurrent_forward(&trained, &example);
        assert!(forward.rosa_cache.is_some());
        assert_eq!(forward.rosa_input_start, Some(0));
        assert_eq!(forward.rosa_cache.as_ref().unwrap().inputs.len(), 4);
        let generated = generate_text(&trained, "a bounded", 8, 0.8, 123).unwrap();
        assert_eq!(generated.chars().count(), 8);

        save_checkpoint(&checkpoint, &trained).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert!(payload["recurrent"]["rosa_adapter"]["embedding_zero"].is_array());
        assert_eq!(
            payload["recurrent"]["rosa_adapter"]["input_gradient_tau_micros"],
            2_500
        );
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, trained);
        assert_eq!(
            generate_text(&loaded, "a bounded", 8, 0.8, 123).unwrap(),
            generated
        );

        let mut legacy_v25 = payload.clone();
        legacy_v25["version"] = json!(25);
        let recurrent = legacy_v25["recurrent"].as_object_mut().unwrap();
        recurrent.remove("rosa_recurrence");
        for layer in recurrent["additional_layers"].as_array_mut().unwrap() {
            layer.as_object_mut().unwrap().remove("rosa_recurrence");
        }
        std::fs::write(
            &legacy_v25_checkpoint,
            serde_json::to_vec(&legacy_v25).unwrap(),
        )
        .unwrap();
        let loaded_v25 = load_checkpoint(&legacy_v25_checkpoint).unwrap();
        assert_eq!(loaded_v25, trained);
        let legacy_mixer = loaded_v25.recurrent.as_ref().unwrap();
        assert!(legacy_mixer.rosa.is_none());
        assert!(legacy_mixer.rosa_adapter.is_some());
        assert_eq!(
            legacy_mixer.adapter_order,
            vec![PostStackAdapterKind::Rosa],
            "v25 ROSA remains a post-stack adapter, not an ordered recurrence"
        );

        let mut legacy_v20: Value = payload.clone();
        legacy_v20["version"] = json!(20);
        legacy_v20["recurrent"]["rosa_adapter"]
            .as_object_mut()
            .unwrap()
            .remove("input_gradient_tau_micros");
        std::fs::write(
            &legacy_v20_checkpoint,
            serde_json::to_vec(&legacy_v20).unwrap(),
        )
        .unwrap();
        let mut legacy_tau_model = trained.clone();
        legacy_tau_model
            .recurrent
            .as_mut()
            .unwrap()
            .rosa_adapter
            .as_mut()
            .unwrap()
            .input_gradient_tau_micros = crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS;
        assert_eq!(
            load_checkpoint(&legacy_v20_checkpoint).unwrap(),
            legacy_tau_model
        );

        let mut legacy_v11: Value =
            serde_json::from_slice(&encode_checkpoint(&trained).unwrap()).unwrap();
        legacy_v11["version"] = json!(11);
        legacy_v11["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("adapter_order");
        legacy_v11["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("moslora_adapter");
        std::fs::write(
            &legacy_v11_checkpoint,
            serde_json::to_vec(&legacy_v11).unwrap(),
        )
        .unwrap();
        assert_eq!(
            load_checkpoint(&legacy_v11_checkpoint).unwrap(),
            legacy_tau_model
        );

        // A v10 payload has no ROSA tensors. The v10 reader must retain its TTT flag and
        // explicitly default ROSA to off rather than inferring it from newer fields.
        let mut legacy: Value =
            serde_json::from_slice(&encode_checkpoint(&trained).unwrap()).unwrap();
        legacy["version"] = json!(10);
        legacy["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("rosa_adapter");
        std::fs::write(&legacy_checkpoint, serde_json::to_vec(&legacy).unwrap()).unwrap();
        let loaded_v10 = load_checkpoint(&legacy_checkpoint).unwrap();
        assert!(loaded_v10.ttt_e2e);
        assert!(loaded_v10
            .recurrent
            .as_ref()
            .unwrap()
            .rosa_adapter
            .is_none());
        assert_eq!(loaded_v10.recurrent.as_ref().unwrap().adapter, None);

        for path in [
            corpus_path,
            checkpoint,
            legacy_checkpoint,
            legacy_v11_checkpoint,
            legacy_v20_checkpoint,
            legacy_v25_checkpoint,
        ] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn rosa_tail_window_maps_counterfactual_gradients_to_original_sequence_positions() {
        let seed = 0x05ee_d108;
        let config = RecurrentCompositionConfig {
            embedding_dim: 2,
            hidden_dim: 2,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: None,
            moslora_adapter: None,
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: true,
            rosa_input_gradient_tau_micros: crate::rosa::DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS,

            adapter_order: Vec::new(),
        };
        let model = SeededContextModel {
            seed,
            rank: 2,
            context_length: 4,
            context_buckets: 4,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![0.0; 8],
            bias: vec![0.0; 3],
            ttt_e2e: false,
            recurrent: Some(initialize_recurrent_mixer_with_composition(
                seed, 3, &config,
            )),
            media_projectors: None,
            tokenizer: None,
        };
        let context_ids = vec![1; 12];
        let example = RecurrentExample {
            context_bucket: context_bucket(&context_ids, 4, 4, 3),
            context_ids,
            target: 2,
        };
        let embeddings = (0..12)
            .map(|time| vec![0.1 * (time as f32 + 1.0), -0.07 * (time as f32 + 1.0)])
            .collect::<Vec<_>>();
        let forward = recurrent_forward_with_embeddings(&model, &example, &embeddings, None);
        let cache = forward.rosa_cache.as_ref().unwrap();
        assert_eq!(cache.inputs.len(), MAX_ROSA_SEQUENCE_STEPS);
        assert_eq!(forward.rosa_input_start, Some(12 - MAX_ROSA_SEQUENCE_STEPS));

        let mut upstream = vec![vec![0.0; 2]; cache.inputs.len()];
        upstream.last_mut().unwrap().copy_from_slice(&[0.6, -0.4]);
        let rosa_gradients = model
            .recurrent
            .as_ref()
            .unwrap()
            .rosa_adapter
            .as_ref()
            .unwrap()
            .backward(cache, &upstream);
        let mapped = map_rosa_input_gradients(
            &rosa_gradients.input,
            forward.rosa_input_start.unwrap(),
            embeddings.len(),
            2,
        );
        assert!(mapped[..4].iter().all(|gradient| gradient == &[0.0, 0.0]));
        assert_eq!(&mapped[4..], rosa_gradients.input.as_slice());
    }

    #[test]
    fn all_post_stack_adapters_train_adapt_infer_and_round_trip_in_explicit_order() {
        let corpus_path = temporary_path("combined-adapters-training.txt");
        let checkpoint = temporary_path("combined-adapters-v13.json");
        let legacy_checkpoint = temporary_path("combined-adapters-invalid-v12.json");
        std::fs::write(
            &corpus_path,
            "ordered adapters compose after recurrence and learn together. ".repeat(40),
        )
        .unwrap();
        let composition = RecurrentCompositionConfig {
            embedding_dim: 4,
            hidden_dim: 4,
            readout_rank: 2,
            mixer_kinds: vec![RunnableMixerKind::TanhRnn],
            liv_convolution_widths: Vec::new(),
            ttt_hidden_state_configs: Vec::new(),
            titans_configs: Vec::new(),
            rma_configs: Vec::new(),
            adapter: Some(SeededAdapterConfig {
                rank: 2,
                seed_count: 2,
            }),
            moslora_adapter: Some(MosLoraConfig { rank: 2, alpha: 4 }),
            sulora_adapter: None,
            sulora_stack_position: None,
            rosa_adapter: true,
            rosa_input_gradient_tau_micros: 3_000,
            adapter_order: vec![
                PostStackAdapterKind::MosLora,
                PostStackAdapterKind::Rosa,
                PostStackAdapterKind::SeededLegacy,
            ],
        };
        let cancellation = AtomicBool::new(false);
        let trained = run_two_phase_pretraining_with_composition_cancellable(
            &corpus_path,
            TwoPhaseTrainingConfig {
                seed: 0xada7_73a5,
                warmup_epochs: 2,
                context_length: 4,
                learning_rate: 0.06,
                evolve_seed: false,
                evolution_candidates: 2,
                epochs_per_evolution_candidate: 1,
            },
            composition.clone(),
            &cancellation,
            |_| {},
        )
        .unwrap()
        .warmup
        .model;
        validate_model(&trained).unwrap();
        let mixer = trained.recurrent.as_ref().unwrap();
        assert_eq!(mixer.adapter_order, composition.adapter_order);
        assert_eq!(
            mixer
                .rosa_adapter
                .as_ref()
                .unwrap()
                .input_gradient_tau_micros,
            3_000
        );

        let initial = initialize_recurrent_mixer_with_composition(
            trained.seed,
            trained.vocabulary.len(),
            &composition,
        );
        assert_ne!(
            mixer.adapter.as_ref().unwrap().output_factors,
            initial.adapter.as_ref().unwrap().output_factors,
            "legacy seeded adapter must receive ordinary BPTT updates"
        );
        assert_ne!(
            (
                mixer.rosa_adapter.as_ref().unwrap().embedding_zero.clone(),
                mixer.rosa_adapter.as_ref().unwrap().embedding_one.clone(),
            ),
            (
                initial
                    .rosa_adapter
                    .as_ref()
                    .unwrap()
                    .embedding_zero
                    .clone(),
                initial.rosa_adapter.as_ref().unwrap().embedding_one.clone(),
            ),
            "ROSA embeddings must receive ordinary training updates"
        );
        assert_ne!(
            mixer.moslora_adapter.as_ref().unwrap().output_factors,
            initial.moslora_adapter.as_ref().unwrap().output_factors,
            "MoSLoRA factors must receive ordinary BPTT updates"
        );

        let predictions = predict_next_character(&trained, "ordered adapters", 4).unwrap();
        assert_eq!(predictions.len(), 4);
        let mut ttt_model = trained.clone();
        ttt_model.ttt_e2e = true;
        let ttt_adapted = ttt_adapt_model_for_context(&ttt_model, &[1, 2, 3, 1, 2, 3], None);
        let before_ttt = ttt_model.recurrent.as_ref().unwrap();
        let after_ttt = ttt_adapted.recurrent.as_ref().unwrap();
        assert_eq!(
            before_ttt
                .rosa_adapter
                .as_ref()
                .unwrap()
                .input_gradient_tau_micros,
            after_ttt
                .rosa_adapter
                .as_ref()
                .unwrap()
                .input_gradient_tau_micros
        );
        assert_ne!(
            before_ttt.adapter.as_ref().unwrap().output_factors,
            after_ttt.adapter.as_ref().unwrap().output_factors,
            "TTT must include the legacy seeded adapter"
        );
        assert_ne!(
            (
                before_ttt
                    .rosa_adapter
                    .as_ref()
                    .unwrap()
                    .embedding_zero
                    .clone(),
                before_ttt
                    .rosa_adapter
                    .as_ref()
                    .unwrap()
                    .embedding_one
                    .clone(),
            ),
            (
                after_ttt
                    .rosa_adapter
                    .as_ref()
                    .unwrap()
                    .embedding_zero
                    .clone(),
                after_ttt
                    .rosa_adapter
                    .as_ref()
                    .unwrap()
                    .embedding_one
                    .clone(),
            ),
            "TTT must include the learned ROSA embeddings while holding hard routing fixed"
        );
        assert_ne!(
            before_ttt.moslora_adapter.as_ref().unwrap().output_factors,
            after_ttt.moslora_adapter.as_ref().unwrap().output_factors,
            "TTT must include MoSLoRA factors"
        );

        save_checkpoint(&checkpoint, &trained).unwrap();
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        assert_eq!(
            payload["recurrent"]["adapter_order"],
            json!(["moslora", "rosa", "seeded_legacy"])
        );
        assert_eq!(
            payload["recurrent"]["rosa_adapter"]["input_gradient_tau_micros"],
            3_000
        );
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, trained);
        assert_eq!(
            predict_next_character(&loaded, "ordered adapters", 4).unwrap(),
            predictions,
            "inference must preserve the exact post-stack adapter order"
        );

        // Before v13 the format has no explicit order and must reject a newly forged
        // multi-adapter payload rather than silently changing old checkpoint semantics.
        let mut invalid_legacy = payload;
        invalid_legacy["version"] = json!(12);
        invalid_legacy["recurrent"]
            .as_object_mut()
            .unwrap()
            .remove("adapter_order");
        std::fs::write(
            &legacy_checkpoint,
            serde_json::to_vec(&invalid_legacy).unwrap(),
        )
        .unwrap();
        assert!(load_checkpoint(&legacy_checkpoint)
            .unwrap_err()
            .contains("Pre-v13 checkpoints cannot contain multiple post-stack adapters"));

        for path in [corpus_path, checkpoint, legacy_checkpoint] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn paired_media_manifest_ingests_all_supported_modalities_with_local_relative_paths() {
        let root = temporary_path("paired-ingestion");
        std::fs::create_dir_all(&root).unwrap();
        let image_path = root.join("red.png");
        write_test_png(
            &image_path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([230, 20, 10])),
        );
        let audio_path = root.join("tone.wav");
        write_test_wav(&audio_path, 16_000, &[5000; 1280]);
        let video_path = root.join("clip.avi");
        write_test_video(&video_path);
        let manifest = root.join("pairs.jsonl");
        let rows = [
            json!({"media":"red.png", "prompt":"what?", "target":"a"}),
            json!({"media":"tone.wav", "prompt":"heard:", "target":"b"}),
            json!({"media":"clip.avi", "prompt":"scene:", "target":"a"}),
            json!({"media_parts":["red.png", "tone.wav"], "prompt":"mix:", "target":"c"}),
            json!({"media_parts":["tone.wav", "red.png"], "prompt":"reverse:", "target":"d"}),
        ];
        std::fs::write(
            &manifest,
            rows.iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();

        let pairs = load_paired_media_manifest(&manifest, 0x5eed_c0de, 3).unwrap();
        assert_eq!(pairs.len(), 5);
        assert_eq!(pairs[0].prompt, "what?");
        assert_eq!(pairs[1].target, "b");
        assert!(pairs.iter().all(|pair| {
            pair.media_paths
                .iter()
                .all(|media_path| media_path.starts_with(&root))
        }));
        assert!(pairs[0]
            .projected_media
            .tokens
            .iter()
            .all(|token| { token.modality == crate::multimodal::InputModality::ImagePatch }));
        assert!(pairs[1]
            .projected_media
            .tokens
            .iter()
            .all(|token| { token.modality == crate::multimodal::InputModality::AudioChunk }));
        assert!(pairs[2]
            .projected_media
            .tokens
            .iter()
            .any(|token| { token.modality == crate::multimodal::InputModality::VideoFramePatch }));
        assert!(pairs[2]
            .projected_media
            .tokens
            .iter()
            .any(|token| { token.modality == crate::multimodal::InputModality::AudioChunk }));
        let video_tokens = &pairs[2].projected_media.tokens;
        assert!(video_tokens
            .windows(2)
            .all(|window| window[0].timestamp_seconds <= window[1].timestamp_seconds));
        assert!(video_tokens.iter().all(|token| token.media_part_index == 0));
        assert!(video_tokens
            .iter()
            .enumerate()
            .all(|(index, token)| token.sequence_index == index));

        let mixed = &pairs[3].projected_media.tokens;
        assert_eq!(
            mixed.iter().map(|token| token.modality).collect::<Vec<_>>(),
            vec![
                crate::multimodal::InputModality::ImagePatch,
                crate::multimodal::InputModality::AudioChunk,
                crate::multimodal::InputModality::AudioChunk,
            ]
        );
        assert_eq!(
            mixed
                .iter()
                .map(|token| token.media_part_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 1]
        );
        assert_eq!(
            mixed
                .iter()
                .map(|token| token.timestamp_seconds)
                .collect::<Vec<_>>(),
            vec![0.0, 0.0, 0.04]
        );
        assert_eq!(
            mixed
                .iter()
                .map(|token| token.sequence_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            pairs[4]
                .projected_media
                .tokens
                .iter()
                .map(|token| token.modality)
                .collect::<Vec<_>>(),
            vec![
                crate::multimodal::InputModality::AudioChunk,
                crate::multimodal::InputModality::AudioChunk,
                crate::multimodal::InputModality::ImagePatch,
            ],
            "array order must not be replaced with global timestamp sorting"
        );

        std::fs::write(
            &manifest,
            "{\"media\":\"../outside.png\",\"prompt\":\"\",\"target\":\"a\"}",
        )
        .unwrap();
        assert!(load_paired_media_manifest(&manifest, 0x5eed_c0de, 3)
            .unwrap_err()
            .contains("stay relative"));
        std::fs::write(
            &manifest,
            "{\"media_parts\":[],\"prompt\":\"\",\"target\":\"a\"}",
        )
        .unwrap();
        assert!(read_paired_media_manifest_entries(&manifest)
            .unwrap_err()
            .contains("1–8 ordered media parts"));
        let too_many_parts = json!({
            "media_parts": vec!["red.png"; MAX_MEDIA_PARTS_PER_EXAMPLE + 1],
            "prompt": "",
            "target": "a"
        });
        std::fs::write(&manifest, too_many_parts.to_string()).unwrap();
        assert!(read_paired_media_manifest_entries(&manifest)
            .unwrap_err()
            .contains("exceeds the 8-part limit"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn paired_media_editor_manifest_round_trips_relative_paths_and_rejects_escape() {
        let root = temporary_path("paired-editor-format");
        let media_dir = root.join("media");
        std::fs::create_dir_all(&media_dir).unwrap();
        let image_path = media_dir.join("still.png");
        write_test_png(
            &image_path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([190, 35, 70])),
        );
        let audio_path = media_dir.join("tone.wav");
        write_test_wav(&audio_path, 16_000, &[4_000; 640]);
        let manifest = root.join("dataset.jsonl");
        let entries = vec![PairedMediaManifestEntry {
            media_paths: vec![image_path.clone(), audio_path.clone()],
            prompt: "Describe the still: 🌱".into(),
            target: "a small red mark".into(),
        }];

        save_paired_media_manifest(&manifest, &entries).unwrap();
        let saved_line = std::fs::read_to_string(&manifest).unwrap();
        let value: Value = serde_json::from_str(saved_line.trim()).unwrap();
        assert_eq!(
            value["media_parts"],
            json!(["media/still.png", "media/tone.wav"])
        );
        assert_eq!(value["prompt"], entries[0].prompt);
        assert_eq!(value["target"], entries[0].target);
        assert!(!saved_line.contains(&root.to_string_lossy().to_string()));

        let loaded = read_paired_media_manifest_entries(&manifest).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(
            loaded[0].media_paths,
            vec![
                image_path.canonicalize().unwrap(),
                audio_path.canonicalize().unwrap(),
            ]
        );
        assert_eq!(loaded[0].prompt, entries[0].prompt);
        assert_eq!(loaded[0].target, entries[0].target);
        assert_eq!(
            load_paired_media_manifest(&manifest, 0x5eed_c0de, 3).unwrap()[0]
                .projected_media
                .embedding_dim,
            3
        );

        let outside = temporary_path("paired-editor-outside.png");
        write_test_png(
            &outside,
            image::RgbImage::from_pixel(48, 48, image::Rgb([0, 0, 0])),
        );
        let escaping_link = media_dir.join("escape.png");
        std::os::unix::fs::symlink(&outside, &escaping_link).unwrap();
        std::fs::write(
            &manifest,
            "{\"media_parts\":[\"media/still.png\",\"media/escape.png\"],\"prompt\":\"\",\"target\":\"a\"}",
        )
        .unwrap();
        assert!(read_paired_media_manifest_entries(&manifest)
            .unwrap_err()
            .contains("inside the manifest directory"));
        let escaped = vec![PairedMediaManifestEntry {
            media_paths: vec![image_path.clone(), outside.clone()],
            prompt: String::new(),
            target: "no escape".into(),
        }];
        assert!(save_paired_media_manifest(&manifest, &escaped)
            .unwrap_err()
            .contains("inside the manifest directory"));
        let _ = std::fs::remove_file(escaping_link);
        let _ = std::fs::remove_file(outside);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn paired_media_updates_depend_on_media_and_checkpoint_the_learned_recurrent_state() {
        let root = temporary_path("paired-update");
        std::fs::create_dir_all(&root).unwrap();
        let red_path = root.join("red.png");
        let blue_path = root.join("blue.png");
        let audio_path = root.join("tone.wav");
        let video_path = root.join("clip.avi");
        write_test_png(
            &red_path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([255, 0, 0])),
        );
        write_test_png(
            &blue_path,
            image::RgbImage::from_pixel(48, 48, image::Rgb([0, 0, 255])),
        );
        write_test_wav(&audio_path, 16_000, &[5_000; 1280]);
        write_test_video(&video_path);
        let red_manifest = root.join("red.jsonl");
        let blue_manifest = root.join("blue.jsonl");
        let mixed_manifest = root.join("image-audio.jsonl");
        let video_manifest = root.join("video-audio.jsonl");
        std::fs::write(
            &red_manifest,
            "{\"media\":\"red.png\",\"prompt\":\"a\",\"target\":\"ab\"}",
        )
        .unwrap();
        std::fs::write(
            &blue_manifest,
            "{\"media\":\"blue.png\",\"prompt\":\"a\",\"target\":\"ab\"}",
        )
        .unwrap();
        std::fs::write(
            &mixed_manifest,
            "{\"media_parts\":[\"red.png\",\"tone.wav\"],\"prompt\":\"a\",\"target\":\"ab\"}",
        )
        .unwrap();
        std::fs::write(
            &video_manifest,
            "{\"media_parts\":[\"clip.avi\"],\"prompt\":\"a\",\"target\":\"ab\"}",
        )
        .unwrap();

        let original = recurrent_test_model();
        let mut text_only_model = original.clone();
        text_only_model.recurrent = None;
        let text_only_cancellation = AtomicBool::new(false);
        let text_only_error = train_paired_media_text_cancellable(
            text_only_model.clone(),
            &red_manifest,
            1,
            0.05,
            &text_only_cancellation,
            |_| {},
        )
        .unwrap_err();
        assert!(text_only_error.contains("no text-only fallback"));
        let cancellation = AtomicBool::new(false);
        let red = train_paired_media_text_cancellable(
            original.clone(),
            &red_manifest,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        let blue = train_paired_media_text_cancellable(
            original.clone(),
            &blue_manifest,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        let mixed_training = train_paired_media_text_cancellable(
            original.clone(),
            &mixed_manifest,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        let video_training = train_paired_media_text_cancellable(
            original.clone(),
            &video_manifest,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        let embedding_dim = original.recurrent.as_ref().unwrap().embedding_dim;
        let original_projectors = TrainableMediaProjectors::identity(embedding_dim);
        let red_projectors = red.model.media_projectors.as_ref().unwrap();
        let blue_projectors = blue.model.media_projectors.as_ref().unwrap();
        assert_ne!(red_projectors.image, original_projectors.image);
        assert_ne!(blue_projectors.image, original_projectors.image);
        assert_ne!(red_projectors.image, blue_projectors.image);
        assert_eq!(red_projectors.audio, original_projectors.audio);
        assert_eq!(red_projectors.video, original_projectors.video);
        let mixed_projectors = mixed_training.model.media_projectors.as_ref().unwrap();
        assert_ne!(mixed_projectors.image, original_projectors.image);
        assert_ne!(mixed_projectors.audio, original_projectors.audio);
        assert_eq!(mixed_projectors.video, original_projectors.video);
        let video_projectors = video_training.model.media_projectors.as_ref().unwrap();
        assert_eq!(video_projectors.image, original_projectors.image);
        assert_ne!(video_projectors.audio, original_projectors.audio);
        assert_ne!(video_projectors.video, original_projectors.video);

        let red_pair =
            load_paired_media_manifest(&red_manifest, original.seed, embedding_dim).unwrap();
        let blue_pair =
            load_paired_media_manifest(&blue_manifest, original.seed, embedding_dim).unwrap();
        let mixed_pair =
            load_paired_media_manifest(&mixed_manifest, original.seed, embedding_dim).unwrap();
        let video_pair =
            load_paired_media_manifest(&video_manifest, original.seed, embedding_dim).unwrap();
        let mixed_generation = generate_text_with_media_parts(
            &original,
            "a",
            "a",
            &[red_path.clone(), audio_path.clone()],
            8,
            0.8,
            123,
        )
        .unwrap();
        assert_eq!(
            mixed_generation,
            generate_text_with_media_parts(
                &original,
                "a",
                "a",
                &[red_path.clone(), audio_path.clone()],
                8,
                0.8,
                123,
            )
            .unwrap(),
            "combined-media inference must be deterministic for a fixed order and seed"
        );
        let prompt_ids = context_ids_from_text(&red.model, "a");
        let red_inference = recurrent_probabilities_with_multimodal(
            &red.model,
            &prompt_ids,
            &red_pair[0].projected_media,
        );
        assert_eq!(
            red_inference,
            recurrent_probabilities_with_multimodal(
                &red.model,
                &prompt_ids,
                &red_pair[0].projected_media,
            ),
            "same-modality inference must be deterministic"
        );

        let mut ttt_model = original.clone();
        ttt_model.ttt_e2e = true;
        ttt_model.media_projectors = Some(TrainableMediaProjectors::identity(embedding_dim));
        let ttt_example = paired_recurrent_example(&ttt_model, &[1], 2);
        let base_parameter_count = trainable_parameter_vector_for_media(&ttt_model, None).len();
        let red_gradient = crate::ttt_e2e::recurrent_loss_gradient(
            &ttt_model,
            &ttt_example,
            Some(&red_pair[0].projected_media),
        );
        let blue_gradient = crate::ttt_e2e::recurrent_loss_gradient(
            &ttt_model,
            &ttt_example,
            Some(&blue_pair[0].projected_media),
        );
        let mixed_gradient = crate::ttt_e2e::recurrent_loss_gradient(
            &ttt_model,
            &ttt_example,
            Some(&mixed_pair[0].projected_media),
        );
        let projector_size = embedding_dim * embedding_dim;
        assert_eq!(
            red_gradient.len(),
            base_parameter_count + embedding_dim * embedding_dim
        );
        assert_eq!(
            blue_gradient.len(),
            base_parameter_count + embedding_dim * embedding_dim
        );
        assert_eq!(
            mixed_gradient.len(),
            base_parameter_count + 2 * projector_size
        );
        assert!(
            mixed_gradient[base_parameter_count..base_parameter_count + projector_size]
                .iter()
                .any(|gradient| gradient.abs() > 1e-8)
        );
        assert!(mixed_gradient[base_parameter_count + projector_size..]
            .iter()
            .any(|gradient| gradient.abs() > 1e-8));
        assert!(red_gradient[base_parameter_count..]
            .iter()
            .zip(&blue_gradient[base_parameter_count..])
            .any(|(red, blue)| (red - blue).abs() > 1e-8));

        let mut ttt_after_red = ttt_model.clone();
        inner_update_all_parameters(
            &mut ttt_after_red,
            &ttt_example,
            Some(&red_pair[0].projected_media),
            0.1,
        );
        let ttt_projectors = ttt_after_red.media_projectors.as_ref().unwrap();
        assert_ne!(ttt_projectors.image, original_projectors.image);
        assert_eq!(ttt_projectors.audio, original_projectors.audio);
        assert_eq!(ttt_projectors.video, original_projectors.video);

        let mut ttt_after_mixed = ttt_model.clone();
        inner_update_all_parameters(
            &mut ttt_after_mixed,
            &ttt_example,
            Some(&mixed_pair[0].projected_media),
            0.1,
        );
        let mixed_ttt_projectors = ttt_after_mixed.media_projectors.as_ref().unwrap();
        assert_ne!(mixed_ttt_projectors.image, original_projectors.image);
        assert_ne!(mixed_ttt_projectors.audio, original_projectors.audio);
        assert_eq!(mixed_ttt_projectors.video, original_projectors.video);

        let video_gradient = crate::ttt_e2e::recurrent_loss_gradient(
            &ttt_model,
            &ttt_example,
            Some(&video_pair[0].projected_media),
        );
        assert_eq!(
            video_gradient.len(),
            base_parameter_count + 2 * projector_size
        );
        assert!(video_gradient[base_parameter_count..]
            .iter()
            .any(|gradient| gradient.abs() > 1e-8));
        assert!(video_gradient[base_parameter_count + projector_size..]
            .iter()
            .any(|gradient| gradient.abs() > 1e-8));
        let mut ttt_after_video = ttt_model.clone();
        inner_update_all_parameters(
            &mut ttt_after_video,
            &ttt_example,
            Some(&video_pair[0].projected_media),
            0.1,
        );
        let video_ttt_projectors = ttt_after_video.media_projectors.as_ref().unwrap();
        assert_eq!(video_ttt_projectors.image, original_projectors.image);
        assert_ne!(video_ttt_projectors.audio, original_projectors.audio);
        assert_ne!(video_ttt_projectors.video, original_projectors.video);

        let mut text_only_bptt = original.clone();
        text_only_bptt.media_projectors = Some(original_projectors.clone());
        train_recurrent_one_raw(&mut text_only_bptt, &ttt_example, 0.1, None);
        assert_eq!(
            text_only_bptt.media_projectors,
            Some(original_projectors.clone()),
            "text-only BPTT must not change media projectors"
        );

        let mut text_only_ttt = ttt_model.clone();
        inner_update_all_parameters(&mut text_only_ttt, &ttt_example, None, 0.1);
        assert_eq!(
            text_only_ttt.media_projectors, ttt_model.media_projectors,
            "text-only TTT must not change unsupported modality projectors"
        );

        let editor_entry = PairedMediaManifestEntry {
            media_paths: vec![red_path.clone()],
            prompt: "a".into(),
            target: "ab".into(),
        };
        let editor_text_only_error = train_paired_media_entries_cancellable(
            text_only_model,
            std::slice::from_ref(&editor_entry),
            &root,
            1,
            0.05,
            &text_only_cancellation,
            |_| {},
        )
        .unwrap_err();
        assert!(editor_text_only_error.contains("no text-only fallback"));
        let editor_red = train_paired_media_entries_cancellable(
            original.clone(),
            std::slice::from_ref(&editor_entry),
            &root,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        assert_eq!(red.pairs, 1);
        assert_eq!(red.target_characters, 2);
        assert_eq!(red.epochs_completed, 1);
        assert!(red.initial_loss.is_finite() && red.final_loss.is_finite());
        assert_ne!(
            trainable_parameter_vector(&original),
            trainable_parameter_vector(&red.model),
            "paired targets must update the procedural recurrent/readout parameters"
        );
        assert_ne!(
            trainable_parameter_vector(&red.model),
            trainable_parameter_vector(&blue.model),
            "same text paired with different projected media must not silently become text-only"
        );
        assert_eq!(
            editor_red.model, red.model,
            "editor entries must reach the same bounded projection and media-conditioned BPTT path as JSONL"
        );

        let checkpoint = root.join("paired-trained.seedcore.json");
        save_checkpoint(&checkpoint, &red.model).unwrap();
        let loaded = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(loaded, red.model);
        let payload: Value = serde_json::from_slice(&std::fs::read(&checkpoint).unwrap()).unwrap();
        assert_eq!(payload["version"], json!(34));

        let continued_from_memory = train_paired_media_text_cancellable(
            red.model,
            &red_manifest,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        let continued_from_checkpoint = train_paired_media_text_cancellable(
            loaded,
            &red_manifest,
            1,
            0.05,
            &cancellation,
            |_| {},
        )
        .unwrap();
        assert_eq!(
            continued_from_checkpoint.model, continued_from_memory.model,
            "v18 loading must preserve learned projector state and deterministic continuation"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn v17_checkpoint_migrates_without_projectors_and_keeps_legacy_identity_behavior() {
        let model = recurrent_test_model();
        let checkpoint = temporary_path("legacy-v17-no-media-projectors.json");
        let mut payload: Value =
            serde_json::from_slice(&encode_checkpoint(&model).unwrap()).unwrap();
        assert_eq!(payload["version"], 34);
        payload["version"] = json!(17);
        payload.as_object_mut().unwrap().remove("media_projectors");
        std::fs::write(&checkpoint, serde_json::to_vec(&payload).unwrap()).unwrap();

        let migrated = load_checkpoint(&checkpoint).unwrap();
        assert_eq!(migrated, model);
        assert!(migrated.media_projectors.is_none());
        let context = context_ids_from_text(&model, "ab");
        let embedding_dim = model.recurrent.as_ref().unwrap().embedding_dim;
        let media = ProjectedMultimodalInput {
            embedding_dim,
            tokens: vec![crate::multimodal::ProjectedToken {
                modality: InputModality::ImagePatch,
                timestamp_seconds: 0.0,
                media_part_index: 0,
                sequence_index: 0,
                embedding: vec![0.2; embedding_dim],
            }],
        };
        assert_eq!(
            recurrent_probabilities_with_multimodal(&model, &context, &media),
            recurrent_probabilities_with_multimodal(&migrated, &context, &media)
        );
        let _ = std::fs::remove_file(checkpoint);
    }
}

#[cfg(test)]
mod auto_learn_regression_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_model() -> SeededContextModel {
        SeededContextModel {
            seed: 0x5eed,
            rank: 1,
            context_length: 1,
            context_buckets: 2,
            vocabulary: vec!["<unk>".into(), "a".into(), "b".into()],
            coefficients: vec![0.0, 0.0],
            bias: vec![0.0; 3],
            ttt_e2e: false,
            recurrent: None,
            media_projectors: None,
            tokenizer: None,
        }
    }

    #[test]
    fn holdout_evaluator_accepts_a_seed_only_candidate_with_no_regression() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "seedcore-autolearn-regression-{}-{nonce}.txt",
            std::process::id()
        ));
        std::fs::write(&path, "ab".repeat(2_000)).unwrap();

        let baseline = test_model();
        let candidate = SeededContextModel {
            seed: baseline.seed ^ (1 << 9),
            ..baseline.clone()
        };
        let report = evaluate_seed_candidate_on_regression_set(&path, &baseline, &candidate)
            .expect("separate regression corpus should evaluate");

        assert!(report.accepted, "{}", report.reason);
        assert_eq!(report.examples, MAX_AUTO_LEARN_REGRESSION_EXAMPLES);
        assert_eq!(report.baseline_loss, report.candidate_loss);
        assert_eq!(
            report.baseline_accuracy_percent,
            report.candidate_accuracy_percent
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn bounded_even_sampling_handles_zero_and_one_limits() {
        assert!(evenly_sample(vec![1, 2, 3], 0).is_empty());
        assert_eq!(evenly_sample(vec![1, 2, 3], 1), vec![1]);
        assert_eq!(evenly_sample(vec![1, 2, 3], 2), vec![1, 3]);
    }

    #[test]
    fn heldout_quality_guard_rejects_either_loss_or_accuracy_regression() {
        assert!(!auto_learn_quality_guard(1.0, 60.0, 1.01, 61.0));
        assert!(!auto_learn_quality_guard(1.0, 60.0, 0.99, 59.9));
        assert!(auto_learn_quality_guard(1.0, 60.0, 1.0, 60.0));
    }

    #[test]
    fn holdout_evaluator_rejects_parameter_changes_and_incomplete_corpora() {
        let baseline = test_model();
        let mut changed_parameter = baseline.clone();
        changed_parameter.seed ^= 1;
        changed_parameter.bias[0] = 0.1;
        assert!(evaluate_seed_candidate_on_regression_set(
            Path::new("missing-regression-file"),
            &baseline,
            &changed_parameter
        )
        .unwrap_err()
        .contains("seed-only"));

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "seedcore-autolearn-too-small-{}-{nonce}.txt",
            std::process::id()
        ));
        std::fs::write(&path, "ab".repeat(20)).unwrap();
        let candidate = SeededContextModel {
            seed: baseline.seed ^ 1,
            ..baseline.clone()
        };
        assert!(evaluate_seed_candidate_on_regression_set(&path, &baseline, &candidate).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn readout_row_block_evaluation_matches_on_the_fly() {
        let model = test_model();
        let report = super::benchmark_readout_row_block_evaluation(&model, 2, 8).unwrap();
        assert!(report.contexts_evaluated > 0);
        assert!(report.max_probability_difference <= 1e-5);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(
            report.dense_basis_f32_payload_bytes,
            model.context_buckets * model.vocabulary.len() * model.rank * 4
        );
        assert!(report.row_block_payload_bytes <= report.dense_basis_f32_payload_bytes);
    }

    #[test]
    fn procedural_budget_plan_covers_model_manifest_entries() {
        let model = test_model();
        let manifest = model.procedural_manifest();
        let plan = model.procedural_budget_plan(256);
        assert_eq!(plan.entries.len(), manifest.entries.len());
        assert!(plan.max_transient_buffer_bytes() > 0);
        // Every entry should have a sane shape and at least one-row buffer.
        for entry in &plan.entries {
            assert!(entry.row_count > 0);
            assert!(entry.row_width > 0);
            assert!(entry.row_block > 0);
            assert!(entry.pass_count > 0);
            assert!(entry.transient_buffer_bytes >= entry.row_width * 4);
            // If one row fits in budget, the plan should not exceed budget.
            if entry.row_width * 4 <= 256 {
                assert!(entry.transient_buffer_bytes <= 256);
            }
        }
    }

    #[test]
    fn procedural_genome_snapshot_json_round_trips() {
        let model = test_model();
        let json = model.procedural_genome_snapshot_json(Some(256)).unwrap();
        let snapshot =
            crate::procedural::ProceduralGenomeSnapshot::from_json_compatible(&json).unwrap();
        assert_eq!(snapshot.manifest, model.procedural_manifest());
        assert_eq!(snapshot.budget_plan.unwrap().budget_bytes, 256);
    }

    #[test]
    fn row_block_prediction_matches_default_for_non_recurrent_model() {
        let model = test_model();
        let default = super::predict_next_symbols(&model, "a", 3).unwrap();
        let blocked =
            super::predict_next_symbols_with_readout_row_block(&model, "a", 3, 1).unwrap();
        assert_eq!(default.len(), blocked.len());
        for ((lhs_token, lhs_p), (rhs_token, rhs_p)) in default.iter().zip(&blocked) {
            assert_eq!(lhs_token, rhs_token);
            assert!(
                (lhs_p - rhs_p).abs() <= 1e-5,
                "prob mismatch: {lhs_p} vs {rhs_p}"
            );
        }
    }

    #[test]
    fn row_block_character_token_wrappers_match_model_kind() {
        let model = test_model();
        let chars =
            super::predict_next_character_with_readout_row_block(&model, "a", 2, 1).unwrap();
        assert!(!chars.is_empty());
        let err = super::predict_next_token_with_readout_row_block(&model, "a", 2, 1).unwrap_err();
        assert!(err.contains("character-level"));
    }

    #[test]
    fn row_block_generation_matches_default_for_non_recurrent_model() {
        let model = test_model();
        let default = super::generate_text(&model, "a", 16, 1.0, 42).unwrap();
        let blocked =
            super::generate_text_with_readout_row_block(&model, "a", 16, 1.0, 42, 1).unwrap();
        assert_eq!(default, blocked);
    }

    #[test]
    fn row_block_generation_benchmark_reports_match() {
        let model = test_model();
        let report =
            super::benchmark_readout_row_block_generation(&model, "a", 8, 1.0, 42, 1).unwrap();
        assert!(report.output_matches);
        assert_eq!(report.max_characters, 8);
        assert!(report.row_block_payload_bytes > 0);
        assert!(report.dense_basis_f32_payload_bytes > 0);
    }

    #[test]
    fn model_readout_basis_seed_search_runs_on_actual_model_shape() {
        let model = test_model();
        let report = model
            .approximate_readout_basis_with_seed_search(
                crate::procedural::WeightScheme::Quinary,
                0x1234,
                16,
            )
            .unwrap();
        assert_eq!(
            report.input_width,
            model.context_buckets * model.vocabulary.len()
        );
        assert_eq!(report.output_width, model.rank);
        assert_eq!(report.candidates_evaluated, 16);
        assert!(report.best_mean_squared_error <= report.initial_mean_squared_error);
    }

    #[test]
    fn model_readout_basis_scheme_comparison_runs_on_actual_model_shape() {
        let model = test_model();
        let report = model
            .compare_readout_basis_approximation_schemes(8, 0x1234)
            .unwrap();
        assert_eq!(
            report.input_width,
            model.context_buckets * model.vocabulary.len()
        );
        assert_eq!(report.output_width, model.rank);
        assert_eq!(report.reports.len(), 7);
        for candidate in &report.reports {
            assert_eq!(candidate.candidates_evaluated, 8);
            assert_eq!(candidate.seed_payload_bytes, 8);
            assert_eq!(
                candidate.dense_f32_payload_bytes,
                report.input_width * report.output_width * 4
            );
            assert!(candidate.best_mean_squared_error <= candidate.initial_mean_squared_error);
        }
    }

    #[test]
    fn model_projection_basis_scheme_comparison_requires_hidden_dim() {
        let model = test_model(); // non-recurrent
        let err = model
            .compare_projection_basis_approximation_schemes(8, 0x1234)
            .unwrap_err();
        assert!(err.contains("hidden_dim"));
    }

    #[test]
    fn model_manifest_entry_scheme_comparison_runs() {
        let model = test_model();
        let manifest = model.procedural_manifest();
        let name = manifest.entries[0].name.clone();
        let report = model
            .compare_manifest_entry_approximation_schemes(&name, 8, 0x1234)
            .unwrap();
        assert_eq!(report.reports.len(), 7);
        assert_eq!(
            report.input_width * report.output_width,
            model.context_buckets * model.vocabulary.len() * model.rank
        );
    }

    #[test]
    fn model_readout_basis_scheme_comparison_json_round_trips() {
        let model = test_model();
        let json = model
            .compare_readout_basis_approximation_schemes_json(4, 0x1234)
            .unwrap();
        let report: crate::procedural::SchemeApproximationComparison =
            serde_json::from_str(&json).unwrap();
        assert_eq!(report.reports.len(), 7);
    }
}
