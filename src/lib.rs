#![recursion_limit = "256"]

mod agent;
pub mod agent_memory;
mod alternatives;
#[cfg(target_os = "android")]
mod android_picker;
pub mod api;
mod architecture;
mod atomic_file;
mod auto_learn;
pub mod calibration;
pub mod cascade;
pub mod cluster;
#[cfg(not(target_os = "android"))]
pub mod cloudflare_tunnel;
pub mod combined;
pub mod community_contributions;
pub mod community_contributions_ui;
pub mod community_knowledge;
pub mod conductor_host;
pub mod conversational;
pub mod core_multimodal;
mod corpus_index;
mod corpus_semantics;
pub mod entity_graph;
pub mod eval_harness;
pub mod gated_delta;
pub mod gguf_dequant;
#[cfg(not(target_os = "android"))]
pub mod gguf_runtime;
pub mod gpu;
pub mod gpu_active_jepa;
pub mod gpu_dense_backward;
#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[path = "gpu_jepa.rs"]
pub mod gpu_jepa;
pub mod gpu_liv_backward;
pub mod gpu_pseudo;
pub mod gpu_matrix_recurrence_backward;
pub mod gpu_rosa_sulora_backward;
pub mod gpu_seedify;
pub mod gpu_ttt_hidden_backward;
mod image_input;
pub mod jepa;
pub mod jepa_bridge;
pub mod keimkern;
pub mod library;
pub mod library_tiering;
pub mod lit_tech;
mod low_rank;
pub mod lowram_coding;
mod mcp;
mod media_input;
mod micro_moe;
pub mod mixing_policy;
mod moslora;
pub mod multimodal;
pub mod native_lowbit;
pub mod native_seed;
pub mod natural_intent;
pub mod paradigms_dynamics;
pub mod paradigms_memory;
pub mod paradigms_planning;
pub mod paradigms_training;
mod procedural;
mod procedural_qa;
pub mod provenance;
pub mod pseudo_abstract;
pub mod pseudo_ai;
pub mod pseudo_ai_generation_learning;
pub mod pseudo_bayes;
pub mod pseudo_brain;
pub mod pseudo_csp;
pub mod pseudo_everywhere;
pub mod pseudo_fluency;
pub mod pseudo_equality;
pub mod pseudo_formal;
pub mod pseudo_foundations;
pub mod pseudo_hypernet;
pub mod pseudo_ir;
pub mod pseudo_longform;
pub mod pseudo_structured;
pub mod pseudo_corpus;
pub mod pseudo_kb;
pub mod pseudo_math2;
pub mod pseudo_code2;
pub mod pseudo_sweep_ml;
pub mod pseudo_sweep_nlp;
pub mod pseudo_sweep_reason;
pub mod pseudo_generation;
pub mod pseudo_more_media;
pub mod pseudo_multimodal;
pub mod pseudo_more_ml;
pub mod pseudo_more_reasoning;
pub mod pseudo_more_symbolic;
pub mod pseudo_self_consistency;
pub mod pseudo_symbolic2;
pub mod pseudo_tools;
pub mod public_ota;
mod reservoir;
mod rosa;
mod sandbox;
mod saved_chats;
pub mod seedify;
pub mod seedify_frontier;
pub mod seedify_g128;
pub mod seedify_predict;
pub mod seedify_shared_vocab;
pub mod seedify_v3;
pub mod self_improve;
pub mod session_state;
pub mod shrink_policies;
mod skill_library;
pub mod speculative;
pub mod state_matrix;
mod streaming;
pub mod sulora;
#[cfg(test)]
pub(crate) mod test_support;
pub mod teacher;
pub mod tokenizer;
pub mod tool_sandbox;
mod training;
pub mod ttt_bridge;
mod ttt_e2e;
mod ttt_hidden_state;
pub mod universal_tokenizer;
pub mod update_channel;
pub mod update_security;
mod update_ui;
mod workspace;

pub use training::{
    approximate_model_readout_basis_with_seed_search, benchmark_incremental_tanh_rnn_generation,
    benchmark_projection_basis_row_block, benchmark_readout_row_block_evaluation,
    benchmark_readout_row_block_generation, benchmark_recurrent_projection_row_block_generation,
    benchmark_recurrent_projection_row_block_readout,
    benchmark_seeded_tanh_rnn_projection_inference, benchmark_tanh_rnn_projection_cache_budget,
    benchmark_tanh_rnn_projection_cache_budget_sweep,
    compare_model_manifest_entry_approximation_schemes,
    compare_model_projection_basis_approximation_schemes,
    compare_model_readout_basis_approximation_schemes,
    continue_supervised_token_jsonl_from_model_cancellable,
    continue_tokenized_training_from_model_cancellable, estimate_tanh_rnn_projection_cache_budget,
    evaluate_supervised_token_generation_on_test_tail, generate_text,
    generate_text_with_on_demand_tanh_rnn_projections, generate_text_with_projection_memory_budget,
    generate_text_with_projection_row_block, generate_text_with_readout_row_block,
    generate_text_with_tanh_rnn_projection_cache_budget, load_checkpoint,
    plan_projection_row_block_for_budget, predict_next_character_with_projection_row_block,
    predict_next_character_with_readout_row_block, predict_next_symbols_with_projection_row_block,
    predict_next_symbols_with_readout_row_block, predict_next_token,
    predict_next_token_with_on_demand_tanh_rnn_projections,
    predict_next_token_with_projection_row_block, predict_next_token_with_readout_row_block,
    predict_next_token_with_tanh_rnn_projection_cache_budget,
    predict_next_tokens_with_tanh_rnn_projection_cache_budget,
    probabilities_with_readout_row_block, projection_basis_features_on_the_fly,
    projection_basis_features_with_row_block, recurrent_probabilities_with_projection_row_block,
    recurrent_readout_logits_with_projection_row_block, save_checkpoint,
    train_supervised_token_jsonl_cancellable,
    train_supervised_token_jsonl_with_projection_mode_cancellable,
    train_tokenized_corpus_file_cancellable,
    train_tokenized_corpus_file_with_projection_mode_cancellable,
    IncrementalTanhRnnGenerationBenchmark, ProceduralStorageReport, ProjectionBudgetedGeneration,
    ProjectionRowBlockBenchmark, ProjectionRowBlockPlan, ReadoutRowBlockEvaluationReport,
    ReadoutRowBlockGenerationBenchmark, RecurrentProjectionRowBlockGenerationBenchmark,
    RecurrentProjectionRowBlockReadoutBenchmark, SeedWeightStorageProfile, SeededContextModel,
    SupervisedTokenGenerationEvaluationCase, SupervisedTokenGenerationEvaluationReport,
    SupervisedTokenTrainingReport, TanhRnnProjectionBudgetedGeneration,
    TanhRnnProjectionBudgetedPrediction, TanhRnnProjectionCacheBudgetBenchmark,
    TanhRnnProjectionCacheBudgetEstimate, TanhRnnProjectionCacheBudgetSweep,
    TanhRnnProjectionCacheBudgetSweepPoint, TanhRnnProjectionGenerationStrategy,
    TanhRnnProjectionInferenceBenchmark, TanhRnnProjectionMode,
    TanhRnnProjectionRegenerationBenchmark, TokenTrainingConfig, TokenTrainingReport,
    TrainingProgress,
};

pub use procedural::{
    approximate_target_with_hypernetwork_search,
    approximate_target_with_hypernetwork_search_with_features, approximate_target_with_seed_search,
    compare_approximation_schemes_for_target, pack_readout_ternary, pack_scheme_weights,
    pack_seeded_ternary, plan_row_block_for_budget, run_approximation_scheme_comparison,
    run_hypernetwork_approximation_demo, run_hypernetwork_reconstruction_benchmark,
    run_readout_reconstruction_benchmark, run_reconstruction_tradeoff_benchmark,
    run_scheme_comparison, run_seed_approximation_demo, run_weight_benchmark,
    seeded_tanh_rnn_base_weight, train_xor_with_seed_search, unpack_scheme_weight,
    ApproximationCandidateReport, BenchmarkReport, BlockScaledRecipe,
    HypernetworkApproximationReport, HypernetworkCoordinateFeatures, HypernetworkRecipe,
    HypernetworkReconstructionBenchmark, ManifestBudgetPlan, ManifestBudgetPlanEntry,
    ManifestSummary, ProceduralGenomeSnapshot, ProceduralManifestEntry,
    ProceduralReconstructionManifest, ProceduralTensorKind, ProceduralTensorRecipe,
    ReadoutReconstructionBenchmark, ReadoutTensorRecipe, ReconstructionPlan,
    ReconstructionTradeoffReport, SchemeApproximationComparison, SchemeBenchmark,
    SchemeComparisonReport, SeedApproximationReport, SeedTrainingReport, SeededTernaryLinear,
    WeightScheme, RNN_PROJECTION_SEED_SALT, TANH_RNN_INPUT_GENERATOR_SALT,
    TANH_RNN_RECURRENT_GENERATOR_SALT,
};

use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;

// --- training concurrency cap -------------------------------------
// Training spawns were bounded only by disabled buttons: the spawn
// functions themselves never checked, so a second call (double
// click in one frame, another panel, future callers) started a
// second concurrent trainer overwriting the shared cancel flag and
// progress state. Every spawn_* training entry point now claims
// the single corpus-training slot up front, and the core-lab
// background trainers (which have no running flag) claim this
// process-wide slot for the thread's lifetime.
static CORE_LAB_TRAINING_ACTIVE: AtomicBool = AtomicBool::new(false);

struct TrainingJobGuard;
impl Drop for TrainingJobGuard {
    fn drop(&mut self) {
        CORE_LAB_TRAINING_ACTIVE.store(false, Ordering::SeqCst);
    }
}
/// Claim the core-lab training slot. On success the spawned thread
/// must bind `let _guard = TrainingJobGuard;` so the slot releases
/// when it finishes (including early returns).
fn try_claim_core_lab_training() -> bool {
    CORE_LAB_TRAINING_ACTIVE
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
}
/// A text-only Pseudo-AI answer must never short-circuit a request
/// that carries an attachment: the attachment would be silently
/// ignored (and cleared from the composer as if used). With an
/// attachment present the request routes to the media-conditioned
/// Seeded path, or to the explicit attachment error for backends
/// that cannot process media (PseudoOnly / GGUF).
fn pseudo_short_circuit_allowed(has_attachment: bool) -> bool {
    !has_attachment
}

/// Cheap change fingerprint for the append-mostly chat transcript:
/// length plus FNV-1a over the first/last 128 bytes. Detects
/// appends, clears, and replacements without hashing or cloning
/// the whole transcript per frame.
fn transcript_fingerprint(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let mut h = 0xcbf29ce484222325u64 ^ (bytes.len() as u64).wrapping_mul(0x100000001b3);
    let head = &bytes[..bytes.len().min(128)];
    let tail = &bytes[bytes.len().saturating_sub(128)..];
    for &b in head.iter().chain(tail.iter()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

const TRAINING_ALREADY_RUNNING: &str =
    "A training job is already running; wait for it to finish or cancel it before starting another.";

use std::thread;
use std::time::{Duration, Instant};

#[cfg(not(target_os = "android"))]
pub fn desktop_main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--mcp") => {
            if args.next().is_some() {
                return Err("Usage: seedcore-lab [--mcp]".into());
            }
            mcp::serve().map_err(std::io::Error::other)?;
            Ok(())
        }
        Some("--serve") => {
            // Headless OpenAI-compatible API: --serve [addr] [--checkpoint PATH] [--token TOKEN]
            let mut config = api::ApiConfig::default();
            let rest: Vec<String> = args.collect();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--checkpoint" => {
                        i += 1;
                        config.checkpoint =
                            rest.get(i).cloned().ok_or("--checkpoint needs a path")?;
                    }
                    "--library" => {
                        i += 1;
                        config.library_dir =
                            Some(rest.get(i).cloned().ok_or("--library needs a directory")?);
                    }
                    "--token" => {
                        i += 1;
                        config.token = Some(rest.get(i).cloned().ok_or("--token needs a value")?);
                    }
                    addr if !addr.starts_with("--") => config.addr = addr.to_string(),
                    other => return Err(format!("Unknown --serve argument {other:?}").into()),
                }
                i += 1;
            }
            api::serve(&config).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            Ok(())
        }
        Some("--help") | Some("-h") => {
            println!("Usage: seedcore-lab [--mcp | --serve [addr] [--checkpoint PATH] [--library DIR] [--token TOKEN]]");
            println!("Without arguments, open Synthexis KeimKern Studio (SeedCore Lab).");
            println!(
                "--mcp starts bounded project-context tools over stdio (no network listener)."
            );
            println!(
                "--serve starts the OpenAI-compatible API (default loopback 127.0.0.1:8765; a non-loopback addr such as 0.0.0.0:8765 requires --token with at least 16 characters; checkpoint keimkern-scaled.ckpt; --library DIR of .keimseed/.keimnsd experts, else KEIMKERN_LIBRARY_DIR / ./seedify-library / ~/workspace/seedify-library)."
            );
            Ok(())
        }
        Some(argument) => {
            Err(format!("Unknown argument {argument:?}. Use --help for usage.").into())
        }
        None => {
            let options = eframe::NativeOptions {
                viewport: egui::ViewportBuilder::default()
                    .with_inner_size([1120.0, 880.0])
                    .with_min_inner_size([760.0, 620.0]),
                ..Default::default()
            };
            eframe::run_native(
                "Synthexis KeimKern Studio · SeedCore Lab",
                options,
                Box::new(|creation_context| {
                    apply_studio_theme(&creation_context.egui_ctx);
                    Ok(Box::new(SeedCoreApp::default()))
                }),
            )?;
            Ok(())
        }
    }
}

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: android_activity::AndroidApp) {
    android_picker::install(app.clone());
    let options = eframe::NativeOptions {
        android_app: Some(app),
        viewport: egui::ViewportBuilder::default().with_inner_size([1120.0, 880.0]),
        ..Default::default()
    };
    if let Err(error) = eframe::run_native(
        "Synthexis KeimKern Studio",
        options,
        Box::new(|creation_context| {
            apply_studio_theme(&creation_context.egui_ctx);
            Ok(Box::new(SeedCoreApp::default()))
        }),
    ) {
        eprintln!("Could not start Synthexis KeimKern Studio: {error}");
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MainTab {
    CoreLab,
    TrainingStudio,
    Architecture,
    Assistant,
    Community,
    Updates,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AssistantMode {
    GeneralQuestion,
    CodingDiff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConditioningMedia {
    Image,
    Audio,
    Video,
}

impl ConditioningMedia {
    /// Composer attachment slots, in the order inference combines them.
    const ALL: [Self; 3] = [Self::Image, Self::Audio, Self::Video];

    fn label(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Audio => "Audio",
            Self::Video => "Video",
        }
    }

    fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Image => &["png", "jpg", "jpeg", "bmp"],
            Self::Audio => &[
                "wav", "mp3", "flac", "ogg", "opus", "m4a", "aac", "aif", "aiff", "wma",
            ],
            Self::Video => &[
                "mp4", "m4v", "mov", "mkv", "webm", "avi", "mpeg", "mpg", "wmv",
            ],
        }
    }

    fn limit_hint(self) -> &'static str {
        match self {
            Self::Image => "PNG, JPEG, or BMP; maximum 5 MiB",
            Self::Audio => {
                "WAV, MP3, FLAC, Ogg/Opus, M4A, AAC, AIFF, or WMA; at most 50 MiB and 30 seconds; FFmpeg-build dependent"
            }
            Self::Video => {
                "MP4, M4V, MOV, MKV, WebM, AVI, MPEG, or WMV; at most 50 MiB and 30 seconds; FFmpeg-build dependent"
            }
        }
    }

    fn from_path(path: &std::path::Path) -> Option<Self> {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())?
            .to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|media| media.extensions().contains(&extension.as_str()))
    }

    fn selected_status(self) -> &'static str {
        match self {
            Self::Image => {
                "Image path selected; it will be size-checked and decoded locally on generation."
            }
            Self::Audio => {
                "Audio path selected; FFmpeg will decode a bounded 16 kHz mono stream locally on generation."
            }
            Self::Video => {
                "Video path selected; FFmpeg will sample bounded frames and decode any embedded audio locally on generation."
            }
        }
    }

    fn cleared_status(self) -> &'static str {
        match self {
            Self::Image => "No image attached.",
            Self::Audio => "No audio attached.",
            Self::Video => "No video attached.",
        }
    }

    /// Short composer-chip label: slot kind plus file name (full path stays
    /// available as the chip's hover text).
    fn chip_label(self, path: &str) -> String {
        let trimmed = path.trim();
        let name = std::path::Path::new(trimmed)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| trimmed.to_string());
        const MAX_NAME_CHARS: usize = 30;
        let display = if name.chars().count() > MAX_NAME_CHARS {
            let kept: String = name.chars().take(MAX_NAME_CHARS - 1).collect();
            format!("{kept}…")
        } else {
            name
        };
        format!("{} · {display}", self.label())
    }
}

enum AppEvent {
    Context(Result<(workspace::ProjectSnapshot, String), String>),
    Generated {
        mode: AssistantMode,
        result: Result<String, String>,
        conditioned_media: Option<ConditioningMedia>,
        source: String,
        verification_status: Option<String>,
        training_pending: bool,
    },
    PostAnswerTraining(String),
    #[cfg(not(target_os = "android"))]
    GgufScan(Result<Vec<gguf_runtime::GgufFileInfo>, String>),
    #[cfg(not(target_os = "android"))]
    GgufLoaded(Result<Arc<gguf_runtime::GgufRuntime>, String>),
    PatchChecked {
        root: PathBuf,
        patch: String,
        result: Result<String, String>,
    },
    PatchApplied(Result<String, String>),
    SandboxChecked(Result<sandbox::CheckReport, String>),
    BrowserChecked(Result<sandbox::BrowserQaReport, String>),
    AutoLearnCompleted {
        interaction_token: Instant,
        baseline_model: training::SeededContextModel,
        result: Result<auto_learn::AutoLearnRun, String>,
    },
    ProceduralBenchmark(Result<procedural::BenchmarkReport, String>),
    SeedTraining(procedural::SeedTrainingReport),
    LayerStreaming(Result<streaming::StreamingReport, String>),
    Hyperdimensional(alternatives::HyperdimensionalReport),
    Lookup(alternatives::LookupReport),
    Spiking(alternatives::SpikingReport),
    CorpusIndexBuilt(Result<corpus_index::BuildReport, String>),
    CorpusLookup(Result<corpus_index::SearchReport, String>),
    MicroMoe(Result<micro_moe::MicroMoeReport, String>),
    Reservoir(reservoir::ReservoirReport),
    CorpusTrainingProgress(training::TrainingProgress),
    CorpusTraining(Box<Result<training::TrainingReport, String>>),
    TokenCorpusTrainingProgress(training::TrainingProgress),
    TokenCorpusTraining(Box<Result<training::TokenTrainingReport, String>>),
    TokenProjectionBenchmark(Result<Option<training::TanhRnnProjectionInferenceBenchmark>, String>),
    TokenProjectionCacheBudgetBenchmark(
        Result<Option<training::TanhRnnProjectionCacheBudgetBenchmark>, String>,
    ),
    TokenProjectionCacheBudgetSweepBenchmark(
        Result<Option<training::TanhRnnProjectionCacheBudgetSweep>, String>,
    ),
    IncrementalGenerationBenchmark(
        Result<Option<training::IncrementalTanhRnnGenerationBenchmark>, String>,
    ),
    SupervisedTokenTrainingProgress(training::TrainingProgress),
    SupervisedTokenTraining(Box<Result<training::SupervisedTokenTrainingReport, String>>),
    SupervisedTokenGenerationEvaluation(
        Box<Result<training::SupervisedTokenGenerationEvaluationReport, String>>,
    ),
    #[cfg(not(target_os = "android"))]
    PairedMediaDraftEntryValidated(Result<training::PairedMediaManifestEntry, String>),
    #[cfg(not(target_os = "android"))]
    PairedMediaPartValidated {
        pair_index: usize,
        result: Result<PathBuf, String>,
    },
    PairedMediaProgress(training::PairedMediaProgress),
    PairedMediaTraining(Box<Result<training::PairedMediaTrainingReport, String>>),
    TwoPhaseProgress(training::TwoPhaseProgress),
    TwoPhaseTraining(Box<Result<training::TwoPhasePretrainingReport, String>>),
    #[cfg(target_os = "android")]
    AndroidPicker {
        action: AndroidPickerAction,
        result: Result<Vec<PathBuf>, String>,
    },
    SeedOptimizerProgress(String),
    SeedOptimizerComparison(Box<Result<training::SeedOptimizerComparisonReport, String>>),
}

#[cfg(target_os = "android")]
#[derive(Debug, Clone)]
enum AndroidPickerAction {
    ContextFile,
    ContextFolder,
    ContextIndexParent,
    RegressionFile,
    SupervisedJsonlFile,
    RegressionFolder,
    DatasetRoot,
    LoadManifest,
    SaveManifest,
    AddMedia,
    AddMediaPart { pair_index: usize },
}

#[derive(Debug, Clone, Copy)]
enum SeedOptimizerChoice {
    Spsa,
    Evolutionary,
}

enum Confirmation {
    ApplyPatch { root: PathBuf, patch: String },
    DeleteSavedChat { id: String, title: String },
}

struct SeedCoreApp {
    main_tab: MainTab,
    settings_open: bool,
    chat_sidebar_open: bool,
    chat_search: String,
    community_contributions: community_contributions::ContributionStore,
    community_contributions_status: String,
    update_ui: update_ui::UpdateUiState,
    architecture_draft: architecture::ArchitectureDraft,
    assistant_mode: AssistantMode,
    include_project_context: bool,
    include_local_corpus_index: bool,
    project_root: String,
    task: String,
    last_user_message: String,
    saved_chat_sessions: Vec<saved_chats::SavedChatSession>,
    active_saved_chat_id: Option<String>,
    chat_store_path: Option<PathBuf>,
    chat_store_status: String,
    assistant_image_path: String,
    assistant_image_status: String,
    assistant_audio_path: String,
    assistant_audio_status: String,
    assistant_video_path: String,
    assistant_video_status: String,
    output_character_limit: u32,
    project_files: usize,
    index_status: String,
    project_context_preview: String,
    project_notes: String,
    project_notes_root: Option<PathBuf>,
    project_notes_dirty: bool,
    project_notes_status: String,
    assistant_output: String,
    assistant_status: String,
    operation_status: String,
    generation_running: bool,
    patch_check_running: bool,
    patch_apply_running: bool,
    sandbox_check_running: bool,
    sandbox_check_kind: sandbox::CheckKind,
    browser_entry_path: String,
    sandbox_apply_draft: bool,
    sandbox_status: String,
    sandbox_report: Option<sandbox::CheckReport>,
    auto_learn_enabled: bool,
    auto_learn_regression_path: String,
    auto_learn_pending: Option<PendingAutoLearn>,
    auto_learn_running: bool,
    auto_learn_status: String,
    auto_learn_quality: Option<training::AutoLearnQualityReport>,
    auto_learn_rollback: Option<(training::SeededContextModel, training::SeededContextModel)>,
    last_user_interaction: Instant,
    checked_patch: Option<(PathBuf, String)>,
    confirmation: Option<Confirmation>,
    core_status: String,
    benchmark_running: bool,
    keimkern_status: Arc<std::sync::Mutex<String>>,
    pseudo_response_conditioner:
        Arc<std::sync::Mutex<crate::pseudo_symbolic2::Symbolic2Engine>>,
    /// Central Executive CfC+DEQ brain bottleneck for GUI Pseudo-AI answers.
    pseudo_brain: Arc<std::sync::Mutex<crate::pseudo_brain::CentralExecutive>>,
    seedify_path: String,
    teacher_path: String,
    teacher2_path: String,
    merge_path: String,
    library_role: String,
    gpu_panel: gpu::GpuPanelState,
    core_mm_panel: core_multimodal::CoreMultimodalPanel,
    combined_registry: combined::LayerRegistry,
    combined_budget_gb: f32,
    combined_role: String,
    chat_ckpt_path: String,
    chat_prompt: String,
    chat_role: String,
    chat_project_path: String,
    chat_temperature: f32,
    chat_top_p: f32,
    chat_transcript: Arc<std::sync::Mutex<String>>,
    /// Render cache for the transcript: (fingerprint, text). The
    /// panel used to clone the whole transcript String every egui
    /// frame (plus an unconditional repaint); now it clones only
    /// when the fingerprint changes.
    chat_transcript_cache: (u64, String),
    chat_session: Arc<std::sync::Mutex<Option<(keimkern::KeimModel, keimkern::KeimState)>>>,
    assistant_backend: api::BackendMode,
    #[cfg(not(target_os = "android"))]
    gguf_device: gguf_runtime::GgufDevice,
    #[cfg(not(target_os = "android"))]
    gguf_output_token_limit: usize,
    #[cfg(not(target_os = "android"))]
    gguf_output_unlimited: bool,
    #[cfg(not(target_os = "android"))]
    gguf_context_limit: usize,
    #[cfg(not(target_os = "android"))]
    gguf_model_path: String,
    #[cfg(not(target_os = "android"))]
    gguf_local_models: Vec<gguf_runtime::GgufFileInfo>,
    #[cfg(not(target_os = "android"))]
    gguf_runtime: Option<Arc<gguf_runtime::GgufRuntime>>,
    #[cfg(not(target_os = "android"))]
    gguf_last_verified_path: Option<PathBuf>,
    #[cfg(not(target_os = "android"))]
    gguf_status: String,
    api_addr: String,
    api_token: String,
    api_server: Arc<std::sync::Mutex<Option<api::ApiServer>>>,
    api_status: Arc<std::sync::Mutex<String>>,
    #[cfg(not(target_os = "android"))]
    cloudflare_tunnel: Arc<std::sync::Mutex<Option<cloudflare_tunnel::CloudflareTunnel>>>,
    #[cfg(not(target_os = "android"))]
    cloudflare_tunnel_status: Arc<std::sync::Mutex<String>>,
    #[cfg(not(target_os = "android"))]
    cloudflare_tunnel_endpoint: Arc<std::sync::Mutex<String>>,
    #[cfg(not(target_os = "android"))]
    cloudflare_tunnel_mode: cloudflare_tunnel::TunnelMode,
    benchmark_report: Option<procedural::BenchmarkReport>,
    seed_search_running: bool,
    seed_report: Option<procedural::SeedTrainingReport>,
    approximation_comparison_report: Option<procedural::SchemeApproximationComparison>,
    hypernetwork_benchmark_report: Option<procedural::HypernetworkReconstructionBenchmark>,
    readout_row_block_generation_benchmark_report:
        Option<training::ReadoutRowBlockGenerationBenchmark>,
    model_readout_scheme_comparison_report: Option<procedural::SchemeApproximationComparison>,
    model_projection_scheme_comparison_report: Option<procedural::SchemeApproximationComparison>,
    model_manifest_entry_scheme_comparison_reports:
        Vec<(String, procedural::SchemeApproximationComparison)>,
    model_projection_row_block_benchmark_report: Option<training::ProjectionRowBlockBenchmark>,
    model_recurrent_projection_row_block_readout_benchmark_report:
        Option<training::RecurrentProjectionRowBlockReadoutBenchmark>,
    model_recurrent_projection_row_block_generation_benchmark_report:
        Option<training::RecurrentProjectionRowBlockGenerationBenchmark>,
    streaming_running: bool,
    streaming_report: Option<streaming::StreamingReport>,
    hyperdimensional_running: bool,
    hyperdimensional_report: Option<alternatives::HyperdimensionalReport>,
    lookup_running: bool,
    lookup_report: Option<alternatives::LookupReport>,
    spiking_running: bool,
    spiking_report: Option<alternatives::SpikingReport>,
    micro_moe_running: bool,
    micro_moe_report: Option<micro_moe::MicroMoeReport>,
    reservoir_running: bool,
    reservoir_report: Option<reservoir::ReservoirReport>,
    corpus_path: String,
    context_corpus_source: String,
    context_corpus_index_parent: String,
    context_corpus_index_running: bool,
    context_corpus_search_running: bool,
    context_corpus_index_status: String,
    context_corpus_build_report: Option<corpus_index::BuildReport>,
    context_corpus_search_report: Option<corpus_index::SearchReport>,
    corpus_preview: String,
    corpus_status: String,
    corpus_training_running: bool,
    corpus_training_cancel: Option<Arc<AtomicBool>>,
    corpus_training_epochs: usize,
    corpus_training_context_length: usize,
    seed_optimizer_candidates: usize,
    seed_optimizer_epochs_per_candidate: usize,
    corpus_training_seed: String,
    corpus_training_learning_rate: f32,
    corpus_training_status: String,
    corpus_training_progress: Option<training::TrainingProgress>,
    corpus_training_report: Option<training::TrainingReport>,
    corpus_training_is_tokenized: bool,
    corpus_training_is_supervised: bool,
    token_training_epochs: usize,
    token_training_context_length: usize,
    token_training_vocabulary_size: usize,
    token_training_min_pair_frequency: usize,
    token_training_learning_rate: f32,
    token_seeded_projection_enabled: bool,
    token_seeded_projection_rank: usize,
    token_training_status: String,
    token_training_progress: Option<training::TrainingProgress>,
    token_training_report: Option<training::TokenTrainingReport>,
    token_projection_benchmark_running: bool,
    token_projection_benchmark_status: String,
    token_projection_benchmark_report: Option<training::TanhRnnProjectionInferenceBenchmark>,
    token_projection_cache_budget_percent: usize,
    token_projection_cache_budget_benchmark_running: bool,
    token_projection_cache_budget_benchmark_status: String,
    token_projection_cache_budget_benchmark_report:
        Option<training::TanhRnnProjectionCacheBudgetBenchmark>,
    token_projection_cache_budget_sweep_report: Option<training::TanhRnnProjectionCacheBudgetSweep>,
    incremental_generation_benchmark_running: bool,
    incremental_generation_benchmark_status: String,
    incremental_generation_benchmark_report:
        Option<training::IncrementalTanhRnnGenerationBenchmark>,
    supervised_jsonl_path: String,
    supervised_training_status: String,
    supervised_training_progress: Option<training::TrainingProgress>,
    supervised_training_report: Option<training::SupervisedTokenTrainingReport>,
    supervised_generation_evaluation_running: bool,
    supervised_generation_evaluation_status: String,
    supervised_generation_evaluation_report:
        Option<training::SupervisedTokenGenerationEvaluationReport>,
    paired_media_manifest_path: String,
    paired_media_dataset_root: String,
    paired_media_dataset: Vec<training::PairedMediaManifestEntry>,
    paired_media_prompt: String,
    paired_media_target: String,
    paired_media_dataset_status: String,
    paired_media_entry_validation_running: bool,
    paired_media_training_status: String,
    paired_media_training_report: Option<training::PairedMediaTrainingReport>,
    two_phase_evolve_seed: bool,
    two_phase_evolution_candidates: usize,
    two_phase_evolution_epochs: usize,
    two_phase_seeded_rnn_projection_enabled: bool,
    two_phase_seeded_rnn_residual_rank: usize,
    two_phase_report: Option<training::TwoPhasePretrainingReport>,
    seed_optimizer_status: String,
    seed_optimizer_comparison: Option<training::SeedOptimizerComparisonReport>,
    trained_model: Option<training::SeededContextModel>,
    pinned_model: Option<training::SeededContextModel>,
    prediction_context: String,
    prediction_output: String,
    checkpoint_path: String,
    checkpoint_status: String,
    persistent_pin_path: String,
    persistent_pin_status: String,
    skill_name: String,
    skill_library_status: String,
    skill_library_names: String,
    model_pin_status: String,
    event_sender: Sender<AppEvent>,
    event_receiver: Receiver<AppEvent>,
    #[cfg(target_os = "android")]
    android_picker_running: bool,
}

#[derive(Clone)]
struct PendingAutoLearn {
    evidence: auto_learn::VerifiedQaEvidence,
    baseline_model: training::SeededContextModel,
}

impl Default for SeedCoreApp {
    fn default() -> Self {
        let (event_sender, event_receiver) = mpsc::channel();
        // Tests must not read the developer's real saved chats or
        // contribution settings: that made Default depend on machine
        // state (a restored last_user_message failed a fresh-session
        // assertion) and let parallel tests observe user data.
        #[cfg(test)]
        let (community_contributions, community_contributions_status) = (
            community_contributions::ContributionStore::default(),
            "test-isolated contribution store".to_string(),
        );
        #[cfg(not(test))]
        let (community_contributions, community_contributions_status) =
            community_contributions::ContributionStore::load_default();
        #[cfg(test)]
        let (chat_store_path, saved_chat_sessions, chat_store_status): (
            Option<std::path::PathBuf>,
            Vec<saved_chats::SavedChatSession>,
            String,
        ) = (None, Vec::new(), "test-isolated chat store".to_string());
        #[cfg(not(test))]
        let (chat_store_path, saved_chat_sessions, chat_store_status) = saved_chats::load_default();
        let active_chat = saved_chat_sessions.first();
        let active_saved_chat_id = active_chat.map(|session| session.id.clone());
        let last_turn = active_chat.and_then(|session| session.turns.last());
        let last_user_message = last_turn.map(|turn| turn.user.clone()).unwrap_or_default();
        let assistant_output = last_turn.map(|turn| turn.assistant.clone()).unwrap_or_default();
        let assistant_mode = last_turn.map_or(AssistantMode::GeneralQuestion, |turn| {
            if turn.mode == "code" { AssistantMode::CodingDiff } else { AssistantMode::GeneralQuestion }
        });
        let assistant_status = if active_chat.is_some() {
            "Welcome back. Your most recent saved chat is ready to continue.".to_string()
        } else {
            "Ready when you are.".to_string()
        };
        let mut pseudo_response_conditioner =
            crate::pseudo_symbolic2::Symbolic2Engine::new();
        if let Err(error) = pseudo_response_conditioner.configure_deq_from_env() {
            eprintln!("ignoring invalid Pseudo-AI DEQ setting: {error}");
        }
        Self {
            main_tab: MainTab::Assistant,
            settings_open: false,
            chat_sidebar_open: true,
            chat_search: String::new(),
            community_contributions,
            community_contributions_status,
            update_ui: update_ui::UpdateUiState::default(),
            architecture_draft: architecture::ArchitectureDraft::chimera_starter(),
            assistant_mode,
            include_project_context: false,
            include_local_corpus_index: false,
            project_root: String::new(),
            task: String::new(),
            last_user_message,
            saved_chat_sessions,
            active_saved_chat_id,
            chat_store_path,
            chat_store_status,
            assistant_image_path: String::new(),
            assistant_image_status: "No image attached. Drop a local image or paste its path."
                .to_string(),
            assistant_audio_path: String::new(),
            assistant_audio_status: "No audio attached. Drop a local audio file or paste its path."
                .to_string(),
            assistant_video_path: String::new(),
            assistant_video_status: "No video attached. Drop a local video file or paste its path."
                .to_string(),
            output_character_limit: 256,
            project_files: 0,
            index_status: "Choose an existing project folder. Scanning is local and bounded."
                .to_string(),
            project_context_preview: String::new(),
            project_notes: String::new(),
            project_notes_root: None,
            project_notes_dirty: false,
            project_notes_status:
                "Saved notes are optional and remain in the selected project folder.".to_string(),
            assistant_output,
            assistant_status,
            operation_status: "Ready. No workspace source files have been changed.".to_string(),
            generation_running: false,
            patch_check_running: false,
            patch_apply_running: false,
            sandbox_check_running: false,
            sandbox_check_kind: sandbox::CheckKind::CargoRust,
            browser_entry_path: "index.html".to_string(),
            sandbox_apply_draft: false,
            sandbox_status: "No isolated project check yet.".to_string(),
            sandbox_report: None,
            auto_learn_enabled: true,
            auto_learn_regression_path: String::new(),
            auto_learn_pending: None,
            auto_learn_running: false,
            auto_learn_status: "Enabled. Run a successful isolated QA check and select a separate held-out regression corpus.".to_string(),
            auto_learn_quality: None,
            auto_learn_rollback: None,
            last_user_interaction: Instant::now(),
            checked_patch: None,
            confirmation: None,
            core_status: "The procedural core is an experiment, not a capable language model yet."
                .to_string(),
            benchmark_running: false,
            keimkern_status: Arc::new(std::sync::Mutex::new("KeimKern core not trained yet this session.".to_string())),
            pseudo_response_conditioner: Arc::new(std::sync::Mutex::new(
                pseudo_response_conditioner,
            )),
            pseudo_brain: Arc::new(std::sync::Mutex::new(
                crate::pseudo_brain::CentralExecutive::new(),
            )),
            seedify_path: String::new(),
            teacher_path: String::new(),
            teacher2_path: String::new(),
            merge_path: String::new(),
            library_role: "coding".to_string(),
            gpu_panel: gpu::GpuPanelState::default(),
            core_mm_panel: core_multimodal::CoreMultimodalPanel::default(),
            combined_registry: combined::LayerRegistry::default(),
            combined_budget_gb: 8.0,
            combined_role: "coding".to_string(),
            chat_ckpt_path: "keimkern-scaled.ckpt".to_string(),
            chat_prompt: String::new(),
            chat_role: "chat".to_string(),
            chat_project_path: String::new(),
            chat_temperature: 0.7,
            chat_top_p: 0.95,
            chat_transcript: Arc::new(std::sync::Mutex::new(String::new())),
            chat_transcript_cache: (0, String::new()),
            chat_session: Arc::new(std::sync::Mutex::new(None)),
            assistant_backend: api::BackendMode::PseudoOnly,
            #[cfg(not(target_os = "android"))]
            gguf_device: gguf_runtime::GgufDevice::Auto,
            #[cfg(not(target_os = "android"))]
            gguf_output_token_limit: 256,
            #[cfg(not(target_os = "android"))]
            gguf_output_unlimited: false,
            #[cfg(not(target_os = "android"))]
            gguf_context_limit: 2_048,
            #[cfg(not(target_os = "android"))]
            gguf_model_path: String::new(),
            #[cfg(not(target_os = "android"))]
            gguf_local_models: Vec::new(),
            #[cfg(not(target_os = "android"))]
            gguf_runtime: None,
            #[cfg(not(target_os = "android"))]
            gguf_last_verified_path: None,
            #[cfg(not(target_os = "android"))]
            gguf_status: "Select a local GGUF file or scan an existing model folder. Models are used in place.".to_string(),
            api_addr: "127.0.0.1:8765".to_string(),
            api_token: String::new(),
            api_server: Arc::new(std::sync::Mutex::new(None)),
            api_status: Arc::new(std::sync::Mutex::new(
                "API stopped. Loopback-only by default; network exposure requires explicit configuration and bearer-token authentication."
                    .to_string(),
            )),
            #[cfg(not(target_os = "android"))]
            cloudflare_tunnel: Arc::new(std::sync::Mutex::new(None)),
            #[cfg(not(target_os = "android"))]
            cloudflare_tunnel_status: Arc::new(std::sync::Mutex::new(
                "Tunnel stopped. It does not start automatically.".to_string(),
            )),
            #[cfg(not(target_os = "android"))]
            cloudflare_tunnel_endpoint: Arc::new(std::sync::Mutex::new(String::new())),
            #[cfg(not(target_os = "android"))]
            cloudflare_tunnel_mode: cloudflare_tunnel::TunnelMode::Quick,
            benchmark_report: None,
            seed_search_running: false,
            seed_report: None,
            approximation_comparison_report: None,
            hypernetwork_benchmark_report: None,
            readout_row_block_generation_benchmark_report: None,
            model_readout_scheme_comparison_report: None,
            model_projection_scheme_comparison_report: None,
            model_manifest_entry_scheme_comparison_reports: Vec::new(),
            model_projection_row_block_benchmark_report: None,
            model_recurrent_projection_row_block_readout_benchmark_report: None,
            model_recurrent_projection_row_block_generation_benchmark_report: None,
            streaming_running: false,
            streaming_report: None,
            hyperdimensional_running: false,
            hyperdimensional_report: None,
            lookup_running: false,
            lookup_report: None,
            spiking_running: false,
            spiking_report: None,
            micro_moe_running: false,
            micro_moe_report: None,
            reservoir_running: false,
            reservoir_report: None,
            corpus_path: String::new(),
            context_corpus_source: String::new(),
            context_corpus_index_parent: String::new(),
            context_corpus_index_running: false,
            context_corpus_search_running: false,
            context_corpus_index_status: "No local corpus index selected. Build one from a chosen text/code/documentation source.".to_string(),
            context_corpus_build_report: None,
            context_corpus_search_report: None,
            corpus_preview: String::new(),
            corpus_status: "No corpus file or folder previewed. Preview reads at most 1 MiB."
                .to_string(),
            corpus_training_running: false,
            corpus_training_cancel: None,
            corpus_training_epochs: 8,
            corpus_training_context_length: 4,
            seed_optimizer_candidates: 4,
            seed_optimizer_epochs_per_candidate: 2,
            corpus_training_seed: "5eedc0de".to_string(),
            corpus_training_learning_rate: 0.08,
            corpus_training_status: "No corpus training run yet.".to_string(),
            corpus_training_progress: None,
            corpus_training_report: None,
            corpus_training_is_tokenized: false,
            corpus_training_is_supervised: false,
            token_training_epochs: training::TokenTrainingConfig::default().epochs,
            token_training_context_length: training::TokenTrainingConfig::default().context_length,
            token_training_vocabulary_size: training::TokenTrainingConfig::default().vocabulary_size,
            token_training_min_pair_frequency: training::TokenTrainingConfig::default().min_pair_frequency,
            token_training_learning_rate: training::TokenTrainingConfig::default().learning_rate,
            token_seeded_projection_enabled: false,
            token_seeded_projection_rank: 1,
            token_training_status: "No BPE token training run yet.".to_string(),
            token_training_progress: None,
            token_training_report: None,
            token_projection_benchmark_running: false,
            token_projection_benchmark_status: "No BPE projection benchmark run yet.".to_string(),
            token_projection_benchmark_report: None,
            token_projection_cache_budget_percent: 50,
            token_projection_cache_budget_benchmark_running: false,
            token_projection_cache_budget_benchmark_status:
                "No projection-cache budget benchmark run yet.".to_string(),
            token_projection_cache_budget_benchmark_report: None,
            token_projection_cache_budget_sweep_report: None,
            incremental_generation_benchmark_running: false,
            incremental_generation_benchmark_status:
                "No standalone incremental-generation benchmark run yet.".to_string(),
            incremental_generation_benchmark_report: None,
            supervised_jsonl_path: String::new(),
            supervised_training_status: "No supervised response-only run yet.".to_string(),
            supervised_training_progress: None,
            supervised_training_report: None,
            supervised_generation_evaluation_running: false,
            supervised_generation_evaluation_status:
                "No held-out response-generation evaluation run yet.".to_string(),
            supervised_generation_evaluation_report: None,
            paired_media_manifest_path: String::new(),
            paired_media_dataset_root: String::new(),
            paired_media_dataset: Vec::new(),
            paired_media_prompt: String::new(),
            paired_media_target: String::new(),
            paired_media_dataset_status: "Choose a dataset folder or open a manifest to begin."
                .into(),
            paired_media_entry_validation_running: false,
            paired_media_training_status:
                "No paired-media training run yet. Requires a recurrent checkpoint.".to_string(),
            paired_media_training_report: None,
            two_phase_evolve_seed: true,
            two_phase_evolution_candidates: 4,
            two_phase_evolution_epochs: 1,
            two_phase_seeded_rnn_projection_enabled: false,
            two_phase_seeded_rnn_residual_rank: 1,
            two_phase_report: None,
            seed_optimizer_status: "No corpus seed-optimizer comparison yet.".to_string(),
            seed_optimizer_comparison: None,
            trained_model: None,
            pinned_model: None,
            prediction_context: String::new(),
            prediction_output: String::new(),
            checkpoint_path: String::new(),
            checkpoint_status: "No checkpoint loaded or saved.".to_string(),
            persistent_pin_path: String::new(),
            persistent_pin_status: "No persistent rollback snapshot saved or restored.".to_string(),
            skill_name: String::new(),
            skill_library_status: "No model-only skill snapshot locked yet.".to_string(),
            skill_library_names: "Refresh to inspect the local Skill Library.".to_string(),
            model_pin_status: "No session model pin.".to_string(),
            event_sender,
            event_receiver,
            #[cfg(target_os = "android")]
            android_picker_running: false,
        }
    }
}

impl SeedCoreApp {
    #[cfg(target_os = "android")]
    fn begin_android_picker(
        &mut self,
        action: AndroidPickerAction,
        request: android_picker::PickerRequest,
    ) {
        if self.android_picker_running {
            self.apply_android_picker_result(
                action,
                Err("Finish the open Android document picker before starting another.".into()),
            );
            return;
        }
        let receiver = match android_picker::start_picker(request) {
            Ok(receiver) => receiver,
            Err(error) => {
                self.apply_android_picker_result(action, Err(error));
                return;
            }
        };
        self.android_picker_running = true;
        let sender = self.event_sender.clone();
        let thread_action = action.clone();
        if let Err(error) = thread::Builder::new()
            .name("keimkern-android-picker-result".into())
            .spawn(move || {
                let result = receiver
                    .recv()
                    .unwrap_or_else(|_| Err("Android document picker closed unexpectedly.".into()));
                let _ = sender.send(AppEvent::AndroidPicker {
                    action: thread_action,
                    result,
                });
            })
        {
            self.android_picker_running = false;
            self.apply_android_picker_result(
                action,
                Err(format!(
                    "Could not wait for the Android picker result: {error}"
                )),
            );
        }
    }

    #[cfg(target_os = "android")]
    fn apply_android_picker_result(
        &mut self,
        action: AndroidPickerAction,
        result: Result<Vec<PathBuf>, String>,
    ) {
        self.android_picker_running = false;
        let paths = match result {
            Ok(paths) if paths.is_empty() => {
                match action {
                    AndroidPickerAction::ContextFile
                    | AndroidPickerAction::ContextFolder
                    | AndroidPickerAction::ContextIndexParent => {
                        self.context_corpus_index_status = "Android picker cancelled.".into();
                    }
                    AndroidPickerAction::RegressionFile | AndroidPickerAction::RegressionFolder => {
                        self.auto_learn_status = "Android picker cancelled.".into();
                    }
                    AndroidPickerAction::SupervisedJsonlFile => {
                        self.supervised_training_status = "Android picker cancelled.".into();
                    }
                    AndroidPickerAction::DatasetRoot
                    | AndroidPickerAction::LoadManifest
                    | AndroidPickerAction::SaveManifest
                    | AndroidPickerAction::AddMedia
                    | AndroidPickerAction::AddMediaPart { .. } => {
                        self.paired_media_dataset_status = "Android picker cancelled.".into();
                    }
                }
                return;
            }
            Ok(paths) => paths,
            Err(error) => {
                match action {
                    AndroidPickerAction::ContextFile
                    | AndroidPickerAction::ContextFolder
                    | AndroidPickerAction::ContextIndexParent => {
                        self.context_corpus_index_status = error;
                    }
                    AndroidPickerAction::RegressionFile | AndroidPickerAction::RegressionFolder => {
                        self.auto_learn_status = error;
                    }
                    AndroidPickerAction::SupervisedJsonlFile => {
                        self.supervised_training_status = error;
                    }
                    AndroidPickerAction::DatasetRoot
                    | AndroidPickerAction::LoadManifest
                    | AndroidPickerAction::SaveManifest
                    | AndroidPickerAction::AddMedia
                    | AndroidPickerAction::AddMediaPart { .. } => {
                        self.paired_media_dataset_status = error;
                    }
                }
                return;
            }
        };
        let Some(path) = paths.first() else {
            return;
        };
        let path = match path.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                let message = format!("Could not resolve Android's staged document: {error}");
                match action {
                    AndroidPickerAction::ContextFile
                    | AndroidPickerAction::ContextFolder
                    | AndroidPickerAction::ContextIndexParent => {
                        self.context_corpus_index_status = message;
                    }
                    AndroidPickerAction::RegressionFile | AndroidPickerAction::RegressionFolder => {
                        self.auto_learn_status = message;
                    }
                    AndroidPickerAction::SupervisedJsonlFile => {
                        self.supervised_training_status = message;
                    }
                    AndroidPickerAction::DatasetRoot
                    | AndroidPickerAction::LoadManifest
                    | AndroidPickerAction::SaveManifest
                    | AndroidPickerAction::AddMedia
                    | AndroidPickerAction::AddMediaPart { .. } => {
                        self.paired_media_dataset_status = message;
                    }
                }
                return;
            }
        };
        match action {
            AndroidPickerAction::ContextFile => {
                self.context_corpus_source = path.to_string_lossy().into_owned();
                self.context_corpus_index_status =
                    "Corpus document imported into app-private storage. Build the index to persist it in the selected destination.".into();
            }
            AndroidPickerAction::ContextFolder => {
                self.context_corpus_source = path.to_string_lossy().into_owned();
                self.context_corpus_index_status =
                    "Corpus folder copied into app-private storage. Hidden files, system roots, symlinks, and secret-like paths are skipped by default.".into();
            }
            AndroidPickerAction::ContextIndexParent => {
                self.context_corpus_index_parent = path.to_string_lossy().into_owned();
                self.context_corpus_index_status = format!(
                    "Index will be stored under {}/.keimkern-corpus-index in app-private storage. The selected Android folder was staged locally; the original provider folder is not modified.",
                    self.context_corpus_index_parent
                );
            }
            AndroidPickerAction::RegressionFile => {
                self.auto_learn_regression_path = path.to_string_lossy().into_owned();
                self.auto_learn_status =
                    "Held-out regression file imported into app-private storage.".into();
            }
            AndroidPickerAction::RegressionFolder => {
                self.auto_learn_regression_path = path.to_string_lossy().into_owned();
                self.auto_learn_status =
                    "Held-out regression folder copied into app-private storage.".into();
            }
            AndroidPickerAction::SupervisedJsonlFile => {
                self.supervised_jsonl_path = path.to_string_lossy().into_owned();
                self.supervised_training_status =
                    "JSONL imported into app-private storage; training will validate schema and bounds before fitting.".into();
            }
            AndroidPickerAction::DatasetRoot => {
                if self.paired_media_dataset.iter().any(|entry| {
                    entry
                        .media_paths
                        .iter()
                        .any(|media_path| !media_path.starts_with(&path))
                }) {
                    self.paired_media_dataset_status =
                        "The staged folder does not contain every current media file; the dataset folder was not changed.".into();
                    return;
                }
                self.paired_media_dataset_root = path.to_string_lossy().into_owned();
                self.paired_media_dataset_status = format!(
                    "Dataset folder copied to app-private storage at {}. Media remains in this staged copy; Android does not write back into the original provider folder.",
                    self.paired_media_dataset_root
                );
            }
            AndroidPickerAction::LoadManifest => {
                self.load_paired_media_dataset_from_path(&path);
                if self.paired_media_dataset_status.starts_with("Loaded ") {
                    self.paired_media_dataset_status.push_str(
                        " The manifest document was staged in app-private storage; import the containing media folder separately if its files are not present.",
                    );
                }
            }
            AndroidPickerAction::SaveManifest => {
                self.paired_media_manifest_path = path.to_string_lossy().into_owned();
                if let Some(parent) = path.parent() {
                    self.paired_media_dataset_root = parent.to_string_lossy().into_owned();
                }
                self.paired_media_dataset_status = format!(
                    "Exported the manifest through Android's document provider and kept a local working copy at {}. Media files were not exported.",
                    self.paired_media_manifest_path
                );
            }
            AndroidPickerAction::AddMedia => {
                self.paired_media_dataset_status = format!(
                    "Imported {} media file(s) into the app-private dataset folder. Android media training is not enabled in this build because the existing decoder depends on desktop ffmpeg/ffprobe; no example was added.",
                    paths.len()
                );
            }
            AndroidPickerAction::AddMediaPart { pair_index } => {
                self.paired_media_dataset_status = format!(
                    "Imported {} media file(s) into the app-private dataset folder for example {}. Android media training is not enabled in this build because the existing decoder depends on desktop ffmpeg/ffprobe; no example was changed.",
                    paths.len(), pair_index + 1
                );
            }
        }
    }

    #[cfg(target_os = "android")]
    fn paired_media_manifest_jsonl(&self) -> Result<String, String> {
        training::validate_paired_media_manifest_entries(&self.paired_media_dataset)?;
        let root = PathBuf::from(self.paired_media_dataset_root.trim())
            .canonicalize()
            .map_err(|error| format!("Choose a staged dataset folder first: {error}"))?;
        let mut contents = String::new();
        for (pair_index, entry) in self.paired_media_dataset.iter().enumerate() {
            let mut relative_paths = Vec::new();
            for (part_index, media_path) in entry.media_paths.iter().enumerate() {
                let media_path = media_path.canonicalize().map_err(|error| {
                    format!(
                        "Pair {} media part {} could not be resolved: {error}",
                        pair_index + 1,
                        part_index + 1
                    )
                })?;
                let relative = media_path.strip_prefix(&root).map_err(|_| {
                    format!(
                        "Pair {} media paths must remain inside the staged dataset folder.",
                        pair_index + 1
                    )
                })?;
                relative_paths.push(relative.to_string_lossy().into_owned());
            }
            let line = serde_json::json!({
                "media_parts": relative_paths,
                "prompt": entry.prompt,
                "target": entry.target,
            });
            contents.push_str(&line.to_string());
            contents.push('\n');
            if contents.len() > 1024 * 1024 {
                return Err("Paired-media manifest exceeds the 1 MiB safety limit.".into());
            }
        }
        Ok(contents)
    }

    fn active_saved_chat(&self) -> Option<&saved_chats::SavedChatSession> {
        let active_id = self.active_saved_chat_id.as_deref()?;
        self.saved_chat_sessions
            .iter()
            .find(|session| session.id == active_id)
    }

    fn persist_saved_chats(&mut self) {
        let Some(path) = self.chat_store_path.clone() else {
            self.chat_store_status =
                "Saved chat storage is unavailable; these sessions last only for this run.".into();
            return;
        };
        self.saved_chat_sessions = saved_chats::normalize_sessions(
            std::mem::take(&mut self.saved_chat_sessions),
        );
        match saved_chats::save(&path, &self.saved_chat_sessions) {
            Ok(()) => {
                self.chat_store_status = "Chats are saved locally on this device.".into();
            }
            Err(error) => {
                self.chat_store_status = format!("Could not save chats locally: {error}");
            }
        }
    }

    fn start_new_saved_chat(&mut self) {
        self.active_saved_chat_id = None;
        self.task.clear();
        self.last_user_message.clear();
        self.assistant_output.clear();
        self.assistant_status = "New chat. Previous sessions remain saved in the sidebar.".into();
        self.checked_patch = None;
        self.sandbox_report = None;
        self.sandbox_status = "No draft to check.".into();
    }

    fn select_saved_chat(&mut self, id: &str) {
        if self.assistant_busy() {
            return;
        }
        let Some(session) = self
            .saved_chat_sessions
            .iter()
            .find(|session| session.id == id)
            .cloned()
        else {
            return;
        };
        self.active_saved_chat_id = Some(session.id.clone());
        self.task.clear();
        self.last_user_message = session
            .turns
            .last()
            .map(|turn| turn.user.clone())
            .unwrap_or_default();
        self.assistant_output = session
            .turns
            .last()
            .map(|turn| turn.assistant.clone())
            .unwrap_or_default();
        if let Some(turn) = session.turns.last() {
            self.assistant_mode = if turn.mode == "code" {
                AssistantMode::CodingDiff
            } else {
                AssistantMode::GeneralQuestion
            };
        }
        self.assistant_status = format!(
            "Opened saved chat · {} exchange(s). New requests continue this conversation.",
            session.turns.len()
        );
        self.checked_patch = None;
        self.sandbox_report = None;
        self.sandbox_status = "No isolated check for this saved draft.".into();
    }

    fn delete_saved_chat(&mut self, id: &str) {
        if self.assistant_busy() {
            return;
        }
        let was_active = self.active_saved_chat_id.as_deref() == Some(id);
        self.saved_chat_sessions.retain(|session| session.id != id);
        if was_active {
            self.start_new_saved_chat();
        }
        self.persist_saved_chats();
        self.chat_store_status = "Saved chat deleted from this device.".into();
    }

    fn ensure_saved_chat_for_request(&mut self, request: &str) -> Result<(), String> {
        let active_exists = self
            .active_saved_chat_id
            .as_ref()
            .is_some_and(|id| self.saved_chat_sessions.iter().any(|chat| &chat.id == id));
        if !active_exists {
            if self.saved_chat_sessions.len() >= saved_chats::MAX_SAVED_SESSIONS {
                return Err(format!(
                    "Saved-chat limit reached ({}). Delete an older session before starting another.",
                    saved_chats::MAX_SAVED_SESSIONS
                ));
            }
            let session = saved_chats::new_session(&saved_chats::title_from_prompt(request));
            self.active_saved_chat_id = Some(session.id.clone());
            self.saved_chat_sessions.push(session);
        }
        let active_id = self.active_saved_chat_id.clone().expect("active chat was created");
        let mode = if self.assistant_mode == AssistantMode::CodingDiff {
            "code"
        } else {
            "ask"
        };
        let session = self
            .saved_chat_sessions
            .iter_mut()
            .find(|session| session.id == active_id)
            .expect("active chat exists");
        if session.turns.len() >= saved_chats::MAX_TURNS_PER_SESSION {
            session.turns.remove(0);
        }
        session.turns.push(saved_chats::ChatTurn {
            user: saved_chats::bounded_text(request, saved_chats::MAX_MESSAGE_BYTES),
            assistant: String::new(),
            mode: mode.into(),
        });
        session.updated_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.persist_saved_chats();
        Ok(())
    }

    fn save_active_chat_reply(&mut self) {
        let Some(active_id) = self.active_saved_chat_id.as_deref() else {
            return;
        };
        let answer = saved_chats::bounded_text(
            &self.assistant_output,
            saved_chats::MAX_MESSAGE_BYTES,
        );
        if let Some(session) = self
            .saved_chat_sessions
            .iter_mut()
            .find(|session| session.id == active_id)
        {
            if let Some(turn) = session.turns.last_mut() {
                turn.assistant = answer;
                session.updated_at = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
            }
        }
        self.persist_saved_chats();
    }

    fn recent_chat_context(&self) -> String {
        let Some(session) = self.active_saved_chat() else {
            return String::new();
        };
        let mut recent = Vec::new();
        let mut total_bytes = 0usize;
        for turn in session.turns.iter().rev().take(8) {
            if turn.assistant.trim().is_empty() {
                continue;
            }
            let remaining = (12 * 1024usize).saturating_sub(total_bytes);
            if remaining == 0 {
                break;
            }
            let entry = format!("User: {}\nAssistant: {}", turn.user, turn.assistant);
            let truncated = entry.len() > remaining;
            let bounded_entry = saved_chats::bounded_text(&entry, remaining);
            total_bytes += bounded_entry.len();
            recent.push(bounded_entry);
            if truncated {
                break;
            }
        }
        recent.reverse();
        recent.join("\n\n")
    }

    fn render_studio_navigation(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        ui.small(egui::RichText::new("STUDIO").strong().color(egui::Color32::from_rgb(142, 162, 185)));
        ui.separator();
        for (tab, label) in [
            (MainTab::Assistant, "◉  Assistant"),
            (MainTab::CoreLab, "⌂  Core lab"),
            (MainTab::TrainingStudio, "↗  Training"),
            (MainTab::Architecture, "◇  Architecture"),
            (MainTab::Community, "◎  Community"),
        ] {
            if ui.selectable_label(self.main_tab == tab, label).clicked() {
                self.main_tab = tab;
            }
        }
        ui.add_space(8.0);
        ui.separator();
        ui.small("Local-first research studio");
        ui.small("Your projects stay on this device.");
    }

    fn render_chat_sessions_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Chats");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Hide").on_hover_text("Hide chat history").clicked() {
                    self.chat_sidebar_open = false;
                }
            });
        });
        if ui
            .add_enabled(!self.assistant_busy(), egui::Button::new("＋  New chat"))
            .clicked()
        {
            self.start_new_saved_chat();
        }
        ui.horizontal(|ui| {
            let search_width = (ui.available_width() - 30.0).max(80.0);
            ui.add(egui::TextEdit::singleline(&mut self.chat_search)
                .desired_width(search_width)
                .hint_text("Find a chat"));
            if !self.chat_search.is_empty() && ui.small_button("×").clicked() {
                self.chat_search.clear();
            }
        });
        ui.small(&self.chat_store_status);
        ui.separator();

        let mut sessions = self.saved_chat_sessions.iter().map(|session| (
            session.id.clone(),
            session.title.clone(),
            session.updated_at,
            session.turns.len(),
            session.turns.last().map(|turn| turn.user.clone()).unwrap_or_default(),
        )).collect::<Vec<_>>();
        let search = self.chat_search.trim().to_lowercase();
        sessions.retain(|(_, title, _, _, preview)| {
            search.is_empty() || title.to_lowercase().contains(&search)
                || preview.to_lowercase().contains(&search)
        });
        sessions.sort_by(|left, right| right.2.cmp(&left.2));
        let busy = self.assistant_busy();
        let mut delete_chat = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            if sessions.is_empty() {
                ui.add_space(8.0);
                ui.small(if self.saved_chat_sessions.is_empty() {
                    "Your saved conversations will appear here."
                } else {
                    "No chats match that search."
                });
            }
            for (id, title, updated_at, turns, preview) in sessions {
                let selected = self.active_saved_chat_id.as_deref() == Some(id.as_str());
                let display_title = saved_chats::bounded_text(&title, 32);
                ui.push_id(&id, |ui| {
                    ui.add_enabled_ui(!busy, |ui| {
                        ui.horizontal(|ui| {
                            if ui.selectable_label(selected, egui::RichText::new(&display_title).strong())
                                .on_hover_text(title.as_str()).clicked()
                            {
                                self.select_saved_chat(&id);
                            }
                            if ui.button("×").on_hover_text("Delete this saved chat").clicked() {
                                delete_chat = Some((id.clone(), title.clone()));
                            }
                        });
                    });
                    let age = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default().as_secs().saturating_sub(updated_at);
                    let updated = if age < 60 { "just now".to_string() }
                        else if age < 3_600 { format!("{}m ago", age / 60) }
                        else if age < 86_400 { format!("{}h ago", age / 3_600) }
                        else { format!("{}d ago", age / 86_400) };
                    ui.small(format!("{turns} exchange(s) · {updated}"));
                    if !preview.trim().is_empty() {
                        ui.small(saved_chats::bounded_text(&preview, 64));
                    }
                });
            }
        });
        if let Some((id, title)) = delete_chat {
            self.confirmation = Some(Confirmation::DeleteSavedChat { id, title });
        }
    }

    fn assistant_busy(&self) -> bool {
        self.generation_running
            || self.patch_check_running
            || self.patch_apply_running
            || self.sandbox_check_running
            || self.auto_learn_running
            || self.corpus_training_running
            || self.context_corpus_index_running
            || self.context_corpus_search_running
    }

    #[cfg(target_os = "android")]
    fn android_picker_is_running(&self) -> bool {
        self.android_picker_running
    }

    #[cfg(not(target_os = "android"))]
    fn android_picker_is_running(&self) -> bool {
        false
    }

    fn load_project_notes(&mut self, root: &std::path::Path) {
        if self.project_notes_dirty {
            self.project_notes_status =
                "Save or discard the current unsaved notes before loading another project's notes."
                    .into();
            return;
        }
        match workspace::read_project_notes(root) {
            Ok(notes) => {
                self.project_notes = notes;
                self.project_notes_root = Some(root.to_path_buf());
                self.project_notes_dirty = false;
                self.project_notes_status = format!(
                    "Loaded {} bytes from {}.",
                    self.project_notes.len(),
                    workspace::PROJECT_NOTES_PATH
                );
            }
            Err(error) => self.project_notes_status = error,
        }
    }

    fn save_project_notes(&mut self, root: &std::path::Path) {
        if self.project_notes_root.as_deref() != Some(root) {
            self.project_notes_status =
                "Load the selected project's notes before saving; notes cannot be written to a different project.".into();
            return;
        }
        match workspace::write_project_notes(root, &self.project_notes) {
            Ok(()) => {
                self.project_notes_dirty = false;
                self.project_notes_status = format!(
                    "Saved {} bytes to {}. Saved notes are included when project context is enabled.",
                    self.project_notes.len(),
                    workspace::PROJECT_NOTES_PATH
                );
            }
            Err(error) => self.project_notes_status = error,
        }
    }

    fn discard_project_notes(&mut self) {
        let Some(root) = self.project_notes_root.clone() else {
            self.project_notes.clear();
            self.project_notes_dirty = false;
            self.project_notes_status = "Unsaved notes discarded.".into();
            return;
        };
        match workspace::read_project_notes(&root) {
            Ok(notes) => {
                self.project_notes = notes;
                self.project_notes_dirty = false;
                self.project_notes_status = "Unsaved note edits discarded.".into();
            }
            Err(error) => self.project_notes_status = error,
        }
    }

    fn spawn_context_refresh(&mut self) {
        let root = match workspace::canonical_root(self.project_root.trim()) {
            Ok(root) => root,
            Err(error) => {
                self.index_status = error;
                return;
            }
        };
        self.index_status =
            "Scanning text files and refreshing .localloop/project_state.md…".to_string();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-context-index".to_string())
            .spawn(move || {
                let result = workspace::refresh_project_context(&root);
                let _ = sender.send(AppEvent::Context(result));
            })
        {
            self.index_status = format!("Could not start project scan: {error}");
        }
    }

    #[cfg(not(target_os = "android"))]
    fn spawn_gguf_scan(&mut self, root: PathBuf) {
        self.gguf_status = format!("Scanning {} for GGUF files…", root.display());
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("keimkern-gguf-scan".to_string())
            .spawn(move || {
                let result = gguf_runtime::scan_gguf_directory(root);
                let _ = sender.send(AppEvent::GgufScan(result));
            })
        {
            self.gguf_status = format!("Could not start GGUF scan: {error}");
        }
    }

    #[cfg(not(target_os = "android"))]
    fn spawn_gguf_load(&mut self) {
        let path = self.gguf_model_path.trim();
        if path.is_empty() {
            self.gguf_status = "Select a local GGUF model first.".into();
            return;
        }
        let path = PathBuf::from(path);
        let device = self.gguf_device;
        self.gguf_status = format!(
            "Loading {} in place with {device:?} inference…",
            path.display()
        );
        self.gguf_runtime = None;
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("keimkern-gguf-load".to_string())
            .spawn(move || {
                let result =
                    gguf_runtime::GgufRuntime::load_with_device(path, 4096, device).map(Arc::new);
                let _ = sender.send(AppEvent::GgufLoaded(result));
            })
        {
            self.gguf_status = format!("Could not start GGUF loader: {error}");
        }
    }

    fn spawn_generation(&mut self) {
        let corpus_index_path = if self.include_local_corpus_index {
            let parent = self.context_corpus_index_parent.trim();
            if parent.is_empty() {
                self.assistant_status =
                    "Choose the index parent folder before enabling local corpus retrieval.".into();
                return;
            }
            let parent = match PathBuf::from(parent).canonicalize() {
                Ok(parent) if parent.is_dir() => parent,
                Ok(_) => {
                    self.assistant_status =
                        "Corpus-index parent must be an existing directory.".into();
                    return;
                }
                Err(error) => {
                    self.assistant_status = format!("Could not open corpus-index parent: {error}");
                    return;
                }
            };
            Some(parent.join(".keimkern-corpus-index"))
        } else {
            None
        };
        let root =
            if self.assistant_mode == AssistantMode::CodingDiff || self.include_project_context {
                match workspace::canonical_root(self.project_root.trim()) {
                    Ok(root) => Some(root),
                    Err(error) => {
                        self.assistant_status = error;
                        return;
                    }
                }
            } else {
                None
            };
        if root.is_some() && self.project_notes_dirty {
            self.assistant_status =
                "Save or discard unsaved project notes before generating with project context."
                    .into();
            return;
        }
        let prompt = match self.assistant_mode {
            AssistantMode::CodingDiff => agent::make_coding_prompt_with_corpus(
                root.as_deref().expect("coding mode resolves a workspace"),
                &self.task,
                corpus_index_path.as_deref(),
            ),
            AssistantMode::GeneralQuestion => agent::make_question_prompt_with_corpus(
                &self.task,
                root.as_deref(),
                self.include_project_context,
                corpus_index_path.as_deref(),
            ),
        };
        let prompt = match prompt {
            Ok(prompt) => prompt,
            Err(error) => {
                self.assistant_status = error;
                return;
            }
        };
        let image_text = self.task.clone();
        let prior_chat_context = self.recent_chat_context();
        let prompt = if prior_chat_context.is_empty() {
            prompt
        } else {
            format!(
                "Previous conversation for context only:\n{prior_chat_context}\n\nCurrent request:\n{prompt}"
            )
        };
        let backend = self.assistant_backend;
        #[cfg(not(target_os = "android"))]
        let gguf_runtime = if backend == api::BackendMode::Gguf {
            match self.gguf_runtime.clone() {
                Some(runtime) => Some(runtime),
                None => {
                    self.assistant_status =
                        "Load a GGUF model in the dedicated browser before generating.".into();
                    return;
                }
            }
        } else {
            None
        };
        let procedural_model = if backend == api::BackendMode::Seeded {
            match self.trained_model.clone() {
                Some(model) => Some(model),
                None => {
                    self.assistant_status = "Train or load the procedural seed model in Training Studio before using the Seeded backend.".to_string();
                    return;
                }
            }
        } else {
            None
        };
        let chimera_checkpoint_path = self.chat_ckpt_path.clone();
        let attachments = self.composer_attachments();
        let mixed_media = attachments.len() > 1;
        let conditioned_media = attachments.first().map(|(media, _)| *media);
        let media_path = attachments.first().map(|(_, path)| PathBuf::from(path));
        let media_paths = attachments
            .iter()
            .map(|(_, path)| PathBuf::from(path))
            .collect::<Vec<_>>();
        let output_character_limit = self.output_character_limit;
        #[cfg(not(target_os = "android"))]
        let gguf_output_token_cap = if self.gguf_output_unlimited {
            None
        } else {
            Some(self.gguf_output_token_limit.clamp(1, 4_096))
        };
        #[cfg(not(target_os = "android"))]
        let gguf_context_limit = self.gguf_context_limit.clamp(256, 32_768);
        let mode = self.assistant_mode;
        let pseudo_query = if prior_chat_context.is_empty() {
            image_text.clone()
        } else {
            format!("Previous conversation:\n{prior_chat_context}\n\nCurrent user request: {image_text}")
        };
        if let Err(error) = self.ensure_saved_chat_for_request(&image_text) {
            self.assistant_status = error;
            return;
        }
        self.last_user_message = image_text.trim().to_string();
        self.task.clear();
        self.generation_running = true;
        self.checked_patch = None;
        self.assistant_output.clear();
        self.assistant_status = match backend {
            api::BackendMode::Seeded => "Trying Pseudo-AI first; unresolved tasks escalate to the selected Seeded AI model…".to_string(),
            api::BackendMode::Gguf => "Trying Pseudo-AI first; unresolved text tasks use the loaded GGUF plus the Chimera logit bridge…".to_string(),
            api::BackendMode::PseudoOnly => "Pseudo-AI only; unresolved tasks return without model generation…".to_string(),
            api::BackendMode::ChimeraPseudoOnly => "Pseudo-AI only; Chimera recurrence is active and generation is disabled…".to_string(),
        };
        let sender = self.event_sender.clone();
        let pseudo_response_conditioner = self.pseudo_response_conditioner.clone();
        let pseudo_brain = self.pseudo_brain.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-local-generation".to_string())
            .spawn(move || {
                let pseudo_answer = if image_text.trim().is_empty()
                    || !pseudo_short_circuit_allowed(conditioned_media.is_some())
                {
                    None
                } else {
                    let mut pseudo = crate::pseudo_ai::PseudoEngine::with_builtins();
                    if let Err(error) = pseudo.load_community_knowledge_default() {
                        eprintln!("could not load installed community knowledge: {error}");
                    }
                    pseudo
                        .answer_with_generation_memory(&pseudo_query)
                        .filter(|answer| answer.confidence >= 0.8)
                        .map(|answer| {
                            let conditioned = pseudo_response_conditioner
                                .lock()
                                .unwrap()
                                .condition_response(
                                    &pseudo_query,
                                    &answer.text,
                                    answer.mechanism,
                                );
                            // Brain bottleneck: GUI Pseudo-AI answers too.
                            pseudo_brain.lock().unwrap().finalize_answer(
                                &pseudo_query, &conditioned,
                                answer.mechanism, answer.confidence).text
                        })
                };
                let mut verification_status = None;
                let (result, source) = if backend == api::BackendMode::PseudoOnly && conditioned_media.is_some() {
                    (Err("Quick local mode does not process attachments. Choose a trained Seeded model to use local media conditioning.".to_string()), "Pseudo-AI")
                } else if let Some(answer) = pseudo_answer {
                    (Ok(answer), "Pseudo-AI")
                } else if backend == api::BackendMode::Gguf {
                    #[cfg(not(target_os = "android"))]
                    let result = if conditioned_media.is_some() {
                        Err("The selected GGUF runtime is text-only; Pseudo-AI declined this request and local media requires the Seeded backend.".to_string())
                    } else if let Some(runtime) = gguf_runtime.as_ref() {
                        match crate::keimkern::load_checkpoint(&chimera_checkpoint_path) {
                            Ok(mut chimera_model) if chimera_model.tokenizer.is_some() => {
                                if let Err(error) = chimera_model.enable_common_input_v1(32, 0.03) {
                                    Err(format!("Could not migrate Chimera common input: {error}"))
                                } else {
                                let messages = [gguf_runtime::ChatMessage {
                                    role: "user".into(),
                                    content: prompt.clone(),
                                }];
                                let mut chimera_state =
                                    chimera_model.new_state(crate::keimkern::ROLE_CHAT);
                                runtime
                                .generate_with_chimera_controls(
                                    &messages,
                                    gguf_output_token_cap,
                                    gguf_context_limit,
                                    0.8,
                                    0.9,
                                    &chimera_model,
                                    &mut chimera_state,
                                    crate::keimkern::ROLE_CHAT,
                                )
                                .map(|output| {
                                    let settings = &output.settings;
                                    verification_status = Some(format!(
                                        "GGUF {} ({}; quantization {}) escalated after Pseudo-AI declined; structural Chimera fusion covered {}/{} sampled tokens and stepped {} EOG token(s), with {} typed control/EOG IDs. Tuning-fit-only input/output cosine {:.3}/{:.3} over {} anchors; semantic alignment status: {}. Shared-BPE text {}, opaque text projected from exact source rows {}, exact BPE matches {}/{} vocabulary entries, explicitly Unused placeholders masked {}. Settings: K/V cache {}/{}, {}; context {}/{}, batch/ubatch {}/{}, decode/batch threads {}/{} on {}. This is exact-file/checkpoint structural evidence only; native GGUF layers remain active.",
                                        runtime.model_name(),
                                        runtime.source(),
                                        runtime.quantization().unwrap_or("unknown"),
                                        output.chimera_fused_steps,
                                        output.chimera_generated_tokens,
                                        output.chimera_eog_tokens_stepped,
                                        output.chimera_typed_special_tokens,
                                        output.chimera_tuning_input_cosine,
                                        output.chimera_tuning_output_cosine,
                                        output.chimera_alignment_tuning_samples,
                                        output.chimera_semantic_alignment_status,
                                        output.chimera_mapped_pieces,
                                        output.chimera_projected_text_tokens,
                                        output.chimera_vocab_matches,
                                        output.chimera_vocab_size,
                                        output.chimera_unused_tokens,
                                        settings.kv_cache_k,
                                        settings.kv_cache_v,
                                        settings.kv_cache_status,
                                        settings.context_tokens,
                                        settings.requested_context_tokens,
                                        settings.batch_tokens,
                                        settings.microbatch_tokens,
                                        settings.decode_threads,
                                        settings.batch_threads,
                                        settings.device
                                    ));
                                    output.text
                                })
                                }
                            }
                            Ok(_) => Err(format!(
                                "Checkpoint {} has no BPE tokenizer; Chimera token alignment is unavailable.",
                                chimera_checkpoint_path
                            )),
                            Err(error) => Err(format!(
                                "Could not load Chimera checkpoint {}: {error}",
                                chimera_checkpoint_path
                            )),
                        }
                    } else {
                        Err("GGUF backend selected without a loaded runtime.".into())
                    };
                    #[cfg(target_os = "android")]
                    let result: Result<String, String> = Err("GGUF inference is unavailable in this Android build.".into());
                    (result, "GGUF")
                } else if backend == api::BackendMode::PseudoOnly {
                    (Err("Quick local mode could not find a confident built-in/community answer. Open Model & runtime and choose a trained Seeded model or a local GGUF model for open-ended generation.".to_string()), "Pseudo-AI")
                } else {
                    let result = if let Some(procedural_model) = procedural_model.as_ref() {
                        if mixed_media {
                            training::generate_text_with_media_parts(
                                procedural_model,
                                &prompt,
                                &image_text,
                                &media_paths,
                                output_character_limit as usize,
                                0.8,
                                0,
                            )
                        } else {
                            match (conditioned_media, media_path.as_deref()) {
                                (Some(ConditioningMedia::Image), Some(path)) => {
                                    training::generate_text_with_image(
                                        procedural_model,
                                        &prompt,
                                        &image_text,
                                        path,
                                        output_character_limit as usize,
                                        0.8,
                                        0,
                                    )
                                }
                                (Some(ConditioningMedia::Audio), Some(path)) => {
                                    training::generate_text_with_audio(
                                        procedural_model,
                                        &prompt,
                                        &image_text,
                                        path,
                                        output_character_limit as usize,
                                        0.8,
                                        0,
                                    )
                                }
                                (Some(ConditioningMedia::Video), Some(path)) => {
                                    training::generate_text_with_video(
                                        procedural_model,
                                        &prompt,
                                        &image_text,
                                        path,
                                        output_character_limit as usize,
                                        0.8,
                                        0,
                                    )
                                }
                                (None, None) => training::generate_text(
                                    procedural_model,
                                    &prompt,
                                    output_character_limit as usize,
                                    0.8,
                                    0,
                                ),
                                _ => Err("Could not resolve the selected local media path.".to_string()),
                            }
                        }
                    } else {
                        Err("Seeded backend selected without a loaded procedural model.".into())
                    };
                    (result, "Seeded AI")
                };
                let training_pending = backend != api::BackendMode::PseudoOnly
                    && result.as_ref().is_ok_and(|answer| !answer.trim().is_empty())
                    && !image_text.trim().is_empty();
                let skipped_training = match result.as_ref() {
                    Ok(answer) if answer.trim().is_empty() => Some(
                        "Post-answer training skipped because generation returned an empty answer.".to_string(),
                    ),
                    Ok(_) if image_text.trim().is_empty() => Some(
                        "Post-answer training skipped: no text query was available for the selected response.".to_string(),
                    ),
                    Err(_) => Some(
                        "Post-answer training skipped because generation did not complete.".to_string(),
                    ),
                    _ => None,
                };
                if let Some(skipped) = skipped_training {
                    verification_status = Some(match verification_status {
                        Some(previous) => format!("{previous} {skipped}"),
                        None => skipped,
                    });
                }
                let _ = sender.send(AppEvent::Generated {
                    mode,
                    result: result.clone(),
                    conditioned_media,
                    source: source.to_string(),
                    verification_status,
                    training_pending,
                });

                if training_pending {
                    let post_answer_training = match result.as_ref() {
                        Ok(answer) => {
                            match crate::keimkern::load_checkpoint(&chimera_checkpoint_path) {
                                Ok(mut model) => {
                                    let migration = model.enable_common_input_v1(32, 0.03);
                                    if let Err(error) = migration {
                                        format!("Post-answer training could not migrate common input: {error}")
                                    } else { match crate::keimkern::train_online_turn_and_save(
                                        &mut model,
                                        &image_text,
                                        answer,
                                        crate::keimkern::ROLE_CHAT,
                                        &chimera_checkpoint_path,
                                    ) {
                                    Ok((report, bytes)) => {
                                        let (checkpoint_format, output_mode) = match
                                            model.common_output_representation_version()
                                        {
                                            Some(crate::keimkern::COMMON_OUTPUT_BYTE_GENERATION_VERSION) => {
                                                ("KEIMKRN7", "trained-byte-only generation enabled")
                                            }
                                            Some(crate::keimkern::COMMON_OUTPUT_UNRESTRICTED_BYTE_GENERATION_VERSION) => {
                                                ("KEIMKRN8", "unrestricted byte generation enabled")
                                            }
                                            _ => ("KEIMKRN6", "native-BPE generation"),
                                        };
                                        format!(
                                            "Post-answer full-model training saved: {} target tokens, loss {:.4}, {checkpoint_format} checkpoint {bytes} bytes; generation input uses common byte/event encoding, {output_mode}.",
                                            report.tokens, report.final_loss
                                        )
                                    }
                                    Err(error) => format!("Post-answer training did not run: {error}"),
                                }}},
                                Err(error) => format!(
                                    "Post-answer training did not run because the Chimera checkpoint could not be loaded: {error}"
                                ),
                            }
                        }
                        Err(_) => unreachable!("training is pending only for a completed response"),
                    };
                    let _ = sender.send(AppEvent::PostAnswerTraining(post_answer_training));
                }
            })
        {
            self.generation_running = false;
            self.assistant_status = format!("Could not start local generation: {error}");
            self.save_active_chat_reply();
        } else {
            // Successful send: attachments belong to the message just sent,
            // so the composer starts empty for the next one. Validation
            // failures above return early and keep them attached.
            self.clear_composer_attachments();
        }
    }

    fn check_patch(&mut self) {
        let root = match workspace::canonical_root(self.project_root.trim()) {
            Ok(root) => root,
            Err(error) => {
                self.assistant_status = error;
                return;
            }
        };
        let patch = match agent::extract_git_diff(&self.assistant_output) {
            Ok(patch) => patch,
            Err(error) => {
                self.assistant_status = error;
                self.checked_patch = None;
                return;
            }
        };
        self.patch_check_running = true;
        self.checked_patch = None;
        self.assistant_status =
            "Checking the patch against the current workspace. This does not edit files…"
                .to_string();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-git-patch-check".to_string())
            .spawn(move || {
                let result = agent::check_git_patch(&root, &patch);
                let _ = sender.send(AppEvent::PatchChecked {
                    root,
                    patch,
                    result,
                });
            })
        {
            self.patch_check_running = false;
            self.assistant_status = format!("Could not start patch check: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn spawn_sandbox_check(&mut self) {
        self.sandbox_status = "The isolated project runner is not available on Android in this build; use the desktop app for Cargo, TypeScript, or browser checks.".into();
    }

    #[cfg(not(target_os = "android"))]
    fn spawn_sandbox_check(&mut self) {
        let root = match workspace::canonical_root(self.project_root.trim()) {
            Ok(root) => root,
            Err(error) => {
                self.sandbox_status = error;
                return;
            }
        };
        let patch = if self.sandbox_apply_draft {
            match agent::extract_git_diff(&self.assistant_output) {
                Ok(patch) => Some(patch),
                Err(error) => {
                    self.sandbox_status = error;
                    return;
                }
            }
        } else {
            None
        };
        let kind = self.sandbox_check_kind;
        let browser_entry = self.browser_entry_path.clone();
        self.sandbox_check_running = true;
        self.sandbox_report = None;
        self.auto_learn_pending = None;
        self.sandbox_status = if patch.is_some() {
            format!(
                "Applying the draft only to a bounded temporary copy, then running {}…",
                kind.label()
            )
        } else {
            format!(
                "Copying the project to an isolated temporary workspace, then running {}…",
                kind.label()
            )
        };
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("keimkern-sandbox-check".to_string())
            .spawn(move || {
                if kind == sandbox::CheckKind::HeadlessBrowser {
                    let result = sandbox::run_browser_qa(&root, &browser_entry, patch.as_deref());
                    let _ = sender.send(AppEvent::BrowserChecked(result));
                } else {
                    let result = sandbox::run_check(&root, kind, patch.as_deref());
                    let _ = sender.send(AppEvent::SandboxChecked(result));
                }
            })
        {
            self.sandbox_check_running = false;
            self.sandbox_status = format!("Could not start the sandbox check: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn choose_context_corpus_file(&mut self) {
        self.context_corpus_index_status = "Opening Android document picker…".into();
        self.begin_android_picker(
            AndroidPickerAction::ContextFile,
            android_picker::PickerRequest {
                mode: android_picker::MODE_FILE,
                mime_types: "text/*,application/json,application/toml,application/yaml,*/*".into(),
                allow_multiple: false,
                title: "Choose a local text, code, or documentation file to index".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_context_corpus_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Choose a local text, code, or documentation file to index")
            .add_filter(
                "Text, code, and documentation",
                &[
                    "txt", "md", "rst", "adoc", "rs", "py", "js", "ts", "tsx", "json", "toml",
                    "yaml", "yml", "html", "css", "go", "c", "h", "cpp", "hpp", "sh", "lua", "sql",
                ],
            )
            .pick_file()
        {
            self.context_corpus_source = path.to_string_lossy().into_owned();
            self.context_corpus_index_status =
                "Corpus file selected. Build the index to persist it in the chosen destination."
                    .into();
        }
    }

    #[cfg(target_os = "android")]
    fn choose_context_corpus_folder(&mut self) {
        self.context_corpus_index_status = "Opening Android folder picker; selected contents will be copied into app-private storage…".into();
        self.begin_android_picker(
            AndroidPickerAction::ContextFolder,
            android_picker::PickerRequest {
                mode: android_picker::MODE_TREE,
                mime_types: "*/*".into(),
                allow_multiple: false,
                title: "Choose a local folder of text, code, and documentation".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_context_corpus_folder(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Choose a local folder of text, code, and documentation")
            .pick_folder()
        {
            self.context_corpus_source = path.to_string_lossy().into_owned();
            self.context_corpus_index_status = "Corpus folder selected. Hidden files, system roots, symlinks, and secret-like paths are skipped by default.".into();
        }
    }

    #[cfg(target_os = "android")]
    fn choose_context_corpus_index_parent(&mut self) {
        self.context_corpus_index_status = "Opening Android folder picker; a bounded local copy will be used as the app-private index parent…".into();
        self.begin_android_picker(
            AndroidPickerAction::ContextIndexParent,
            android_picker::PickerRequest {
                mode: android_picker::MODE_TREE,
                mime_types: "*/*".into(),
                allow_multiple: false,
                title: "Choose where the persistent local corpus index will be stored".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_context_corpus_index_parent(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Choose where the persistent local corpus index will be stored")
            .pick_folder()
        {
            self.context_corpus_index_parent = path.to_string_lossy().into_owned();
            self.context_corpus_index_status = format!(
                "Index will be saved under {}/.keimkern-corpus-index.",
                self.context_corpus_index_parent
            );
        }
    }

    fn context_corpus_index_path(&self) -> Result<PathBuf, String> {
        let parent = self.context_corpus_index_parent.trim();
        if parent.is_empty() {
            return Err("Choose an index parent folder first.".into());
        }
        let parent = PathBuf::from(parent)
            .canonicalize()
            .map_err(|error| format!("Could not open index parent folder: {error}"))?;
        if !parent.is_dir() {
            return Err("Index parent must be an existing directory.".into());
        }
        Ok(parent.join(".keimkern-corpus-index"))
    }

    fn spawn_context_corpus_index_build(&mut self) {
        let source = self.context_corpus_source.trim();
        if source.is_empty() {
            self.context_corpus_index_status = "Choose a corpus file or folder first.".into();
            return;
        }
        let index_path = match self.context_corpus_index_path() {
            Ok(path) => path,
            Err(error) => {
                self.context_corpus_index_status = error;
                return;
            }
        };
        let source = PathBuf::from(source);
        let sender = self.event_sender.clone();
        self.context_corpus_index_running = true;
        self.context_corpus_build_report = None;
        self.context_corpus_index_status = "Streaming the selected local corpus into bounded sorted runs; no corpus copy or model backend is created…".into();
        if let Err(error) = thread::Builder::new()
            .name("keimkern-local-corpus-indexer".into())
            .spawn(move || {
                let result = corpus_index::build_index(&source, &index_path);
                let _ = sender.send(AppEvent::CorpusIndexBuilt(result));
            })
        {
            self.context_corpus_index_running = false;
            self.context_corpus_index_status = format!("Could not start corpus indexer: {error}");
        }
    }

    fn spawn_context_corpus_search(&mut self) {
        let query = self.task.trim();
        if query.is_empty() {
            self.context_corpus_index_status =
                "Enter a task or query before searching the corpus.".into();
            return;
        }
        let index_path = match self.context_corpus_index_path() {
            Ok(path) => path,
            Err(error) => {
                self.context_corpus_index_status = error;
                return;
            }
        };
        let query = query.to_string();
        let sender = self.event_sender.clone();
        self.context_corpus_search_running = true;
        self.context_corpus_search_report = None;
        self.context_corpus_index_status =
            "Verifying the persisted index and searching exact phrases plus corpus-derived semantic alternatives…".into();
        if let Err(error) = thread::Builder::new()
            .name("keimkern-local-corpus-lookup".into())
            .spawn(move || {
                let result = corpus_index::DiskCorpusIndex::open(&index_path)
                    .and_then(|index| index.search(&query, 8));
                let _ = sender.send(AppEvent::CorpusLookup(result));
            })
        {
            self.context_corpus_search_running = false;
            self.context_corpus_index_status = format!("Could not start corpus lookup: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn choose_auto_learn_regression_file(&mut self) {
        self.auto_learn_status = "Opening Android document picker…".into();
        self.begin_android_picker(
            AndroidPickerAction::RegressionFile,
            android_picker::PickerRequest {
                mode: android_picker::MODE_FILE,
                mime_types: "text/*,application/json,application/toml,application/yaml,*/*".into(),
                allow_multiple: false,
                title: "Choose a separate held-out regression corpus file".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_auto_learn_regression_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Choose a separate held-out regression corpus file")
            .pick_file()
        {
            self.auto_learn_regression_path = path.to_string_lossy().into_owned();
        }
    }

    #[cfg(target_os = "android")]
    fn choose_auto_learn_regression_folder(&mut self) {
        self.auto_learn_status = "Opening Android folder picker; selected contents will be copied into app-private storage…".into();
        self.begin_android_picker(
            AndroidPickerAction::RegressionFolder,
            android_picker::PickerRequest {
                mode: android_picker::MODE_TREE,
                mime_types: "*/*".into(),
                allow_multiple: false,
                title: "Choose a separate held-out regression corpus folder".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_auto_learn_regression_folder(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Choose a separate held-out regression corpus folder")
            .pick_folder()
        {
            self.auto_learn_regression_path = path.to_string_lossy().into_owned();
        }
    }

    fn queue_auto_learn_evidence(&mut self, report: &sandbox::CheckReport) {
        let evidence = auto_learn::VerifiedQaEvidence::from_isolated_check(report);
        self.queue_verified_auto_learn_evidence(report, evidence);
    }

    fn queue_browser_auto_learn_evidence(&mut self, browser_report: &sandbox::BrowserQaReport) {
        let report = browser_report.report();
        let evidence = auto_learn::VerifiedQaEvidence::from_browser_report(browser_report);
        self.queue_verified_auto_learn_evidence(report, evidence);
    }

    fn queue_verified_auto_learn_evidence(
        &mut self,
        report: &sandbox::CheckReport,
        evidence: Option<auto_learn::VerifiedQaEvidence>,
    ) {
        self.auto_learn_pending = None;
        if !self.auto_learn_enabled {
            self.auto_learn_status =
                "QA finished, but Auto-Learn is disabled; no seed candidate was created.".into();
            return;
        }
        let Some(evidence) = evidence else {
            self.auto_learn_status = if report.success {
                "This result is not eligible evidence (it must be a completed, isolated, bounded check with an exact project fingerprint).".into()
            } else {
                "Rejected: failed, timed-out, incomplete, or unsupported QA results never update seeds.".into()
            };
            return;
        };
        let Some(model) = self.trained_model.clone() else {
            self.auto_learn_status = "QA passed, but no active model existed for this check result; train/load a model, then run QA again.".into();
            return;
        };
        self.auto_learn_pending = Some(PendingAutoLearn {
            evidence,
            baseline_model: model,
        });
        self.auto_learn_status = format!(
            "{} passed for the disposable project snapshot. Candidate evaluation is queued for after more than 10 seconds without UI input; no model change has happened yet.",
            evidence.kind().label()
        );
    }

    fn spawn_idle_auto_learn(&mut self) {
        if !self.auto_learn_enabled
            || self.auto_learn_running
            || self.assistant_busy()
            || self.confirmation.is_some()
            || !self.auto_learn_pending.as_ref().is_some_and(|_| {
                auto_learn::idle_delay_elapsed(self.last_user_interaction, Instant::now())
            })
        {
            return;
        }
        let Some(pending) = self.auto_learn_pending.clone() else {
            return;
        };
        if self.trained_model.as_ref() != Some(&pending.baseline_model) {
            self.auto_learn_pending = None;
            self.auto_learn_status = "Pending evidence expired because the active model changed after QA; run a fresh isolated check.".into();
            return;
        }
        let regression_path = self.auto_learn_regression_path.trim();
        if regression_path.is_empty() {
            self.auto_learn_status = "QA evidence is waiting. Choose a separate held-out regression corpus; the Training Studio corpus is not used automatically.".into();
            return;
        }
        if self.regression_corpus_conflicts_with_training_source() {
            self.auto_learn_status = "The regression corpus overlaps the configured training source. Choose a separate file/folder that was not used for training.".into();
            return;
        }

        let path = PathBuf::from(regression_path);
        let baseline_model = pending.baseline_model.clone();
        let evidence = pending.evidence;
        let interaction_token = self.last_user_interaction;
        let sender = self.event_sender.clone();
        self.auto_learn_pending = None;
        self.auto_learn_running = true;
        self.auto_learn_status = format!(
            "Evaluating one seed-only candidate from {} evidence on the separate regression holdout (at most 512 examples)…",
            evidence.kind().label()
        );
        if let Err(error) = thread::Builder::new()
            .name("keimkern-verified-idle-auto-learn".to_string())
            .spawn(move || {
                let result = auto_learn::evaluate_candidate(&path, &baseline_model, evidence);
                let _ = sender.send(AppEvent::AutoLearnCompleted {
                    interaction_token,
                    baseline_model,
                    result,
                });
            })
        {
            self.auto_learn_running = false;
            self.auto_learn_pending = None;
            self.auto_learn_status =
                format!("Could not start bounded Auto-Learn evaluation: {error}");
        }
    }

    fn regression_corpus_conflicts_with_training_source(&self) -> bool {
        let training = self.corpus_path.trim();
        let regression = self.auto_learn_regression_path.trim();
        if training.is_empty() || regression.is_empty() {
            return false;
        }
        let (Ok(training), Ok(regression)) = (
            PathBuf::from(training).canonicalize(),
            PathBuf::from(regression).canonicalize(),
        ) else {
            return false;
        };
        training.starts_with(&regression) || regression.starts_with(&training)
    }

    fn rollback_last_auto_learn(&mut self) {
        let Some((previous_model, accepted_model)) = self.auto_learn_rollback.clone() else {
            self.auto_learn_status =
                "No Auto-Learn rollback copy is available in this session.".into();
            return;
        };
        if self.trained_model.as_ref() != Some(&accepted_model) {
            self.auto_learn_rollback = None;
            self.auto_learn_status =
                "Rollback copy cleared because the active model changed after Auto-Learn.".into();
            return;
        }
        self.trained_model = Some(previous_model.clone());
        self.auto_learn_rollback = None;
        self.corpus_training_report = None;
        self.corpus_training_progress = None;
        self.prediction_output.clear();
        self.auto_learn_status = format!(
            "Rolled back the last Auto-Learn update to seed {:016x}. This one-step rollback is session-only; use the existing Lock Skill action in Training Studio for a durable versioned snapshot.",
            previous_model.seed
        );
    }

    fn spawn_weight_benchmark(&mut self) {
        self.benchmark_running = true;
        self.core_status =
            "Comparing on-the-fly ternary generation against a materialized dense matrix…"
                .to_string();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-weight-benchmark".to_string())
            .spawn(move || {
                let result = procedural::run_weight_benchmark();
                let _ = sender.send(AppEvent::ProceduralBenchmark(result));
            })
        {
            self.benchmark_running = false;
            self.core_status = format!("Could not start weight benchmark: {error}");
        }
    }

    fn spawn_seed_search(&mut self) {
        if self.seed_search_running || self.corpus_training_running {
            self.core_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        self.seed_search_running = true;
        self.core_status = "Searching seed space on the four XOR examples…".to_string();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-evolutionary-search".to_string())
            .spawn(move || {
                let report = procedural::train_xor_with_seed_search();
                let _ = sender.send(AppEvent::SeedTraining(report));
            })
        {
            self.seed_search_running = false;
            self.core_status = format!("Could not start seed search: {error}");
        }
    }

    fn spawn_corpus_training(&mut self) {
        if self.corpus_training_running {
            self.corpus_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.corpus_training_status = "Enter the local corpus path first.".to_string();
            return;
        }
        let seed_text = self
            .corpus_training_seed
            .trim()
            .strip_prefix("0x")
            .unwrap_or(self.corpus_training_seed.trim());
        let seed = match u64::from_str_radix(seed_text, 16) {
            Ok(seed) => seed,
            Err(_) => {
                self.corpus_training_status =
                    "Seed must be a hexadecimal u64, with or without 0x.".to_string();
                return;
            }
        };
        let corpus_path = PathBuf::from(path);
        let epochs = self.corpus_training_epochs;
        let context_length = self.corpus_training_context_length;
        let learning_rate = self.corpus_training_learning_rate;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = false;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.token_training_progress = None;
        self.token_training_report = None;
        self.prediction_output.clear();
        self.corpus_training_status =
            "Training a small bounded-context character model on a local corpus…".to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-corpus-trainer".to_string())
            .spawn(move || {
                let result = training::train_corpus_file_cancellable(
                    &corpus_path,
                    epochs,
                    seed,
                    learning_rate,
                    context_length,
                    &cancellation,
                    |progress| {
                        let _ = progress_sender.send(AppEvent::CorpusTrainingProgress(progress));
                    },
                );
                let _ = sender.send(AppEvent::CorpusTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_cancel = None;
            self.corpus_training_status = format!("Could not start corpus trainer: {error}");
        }
    }

    fn spawn_token_corpus_training(&mut self) {
        if self.corpus_training_running {
            self.token_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.token_training_status = "Enter the local corpus path first.".to_string();
            return;
        }
        let seed_text = self
            .corpus_training_seed
            .trim()
            .strip_prefix("0x")
            .unwrap_or(self.corpus_training_seed.trim());
        let seed = match u64::from_str_radix(seed_text, 16) {
            Ok(seed) => seed,
            Err(_) => {
                self.token_training_status =
                    "Seed must be a hexadecimal u64, with or without 0x.".to_string();
                return;
            }
        };
        let corpus_path = PathBuf::from(path);
        let config = training::TokenTrainingConfig {
            epochs: self.token_training_epochs,
            seed,
            learning_rate: self.token_training_learning_rate,
            context_length: self.token_training_context_length,
            vocabulary_size: self.token_training_vocabulary_size,
            min_pair_frequency: self.token_training_min_pair_frequency,
        };
        let projection_mode = if self.token_seeded_projection_enabled {
            training::TanhRnnProjectionMode::SeededLowRankResidual {
                residual_rank: self.token_seeded_projection_rank,
            }
        } else {
            training::TanhRnnProjectionMode::Dense
        };
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = true;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.token_training_progress = None;
        self.token_training_report = None;
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.prediction_output.clear();
        self.token_training_status =
            "Training a from-scratch BPE tokenizer and recurrent token model…".to_string();
        self.corpus_training_status =
            "BPE token training is active; see the token-training panel below.".to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-bpe-corpus-trainer".to_string())
            .spawn(move || {
                let result = training::train_tokenized_corpus_file_with_projection_mode_cancellable(
                    &corpus_path,
                    config,
                    projection_mode,
                    &cancellation,
                    |progress| {
                        let _ =
                            progress_sender.send(AppEvent::TokenCorpusTrainingProgress(progress));
                    },
                );
                let _ = sender.send(AppEvent::TokenCorpusTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_is_tokenized = false;
            self.corpus_training_is_supervised = false;
            self.corpus_training_cancel = None;
            self.token_training_status = format!("Could not start token corpus trainer: {error}");
            self.corpus_training_status = self.token_training_status.clone();
        }
    }

    fn spawn_token_corpus_continuation(&mut self) {
        if self.corpus_training_running {
            self.token_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.token_training_status =
                "Train or load a BPE token model before continuing.".to_string();
            return;
        };
        if model.tokenizer.is_none() {
            self.token_training_status =
                "The active checkpoint is character-level; BPE continuation requires a token checkpoint.".to_string();
            return;
        }
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.token_training_status = "Enter the local corpus path first.".to_string();
            return;
        }
        let corpus_path = PathBuf::from(path);
        let epochs = self.token_training_epochs;
        let learning_rate = self.token_training_learning_rate;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = true;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.token_training_progress = None;
        self.token_training_report = None;
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.prediction_output.clear();
        self.token_training_status =
            "Continuing the loaded BPE model with its existing tokenizer and weights…".to_string();
        self.corpus_training_status =
            "BPE token continuation is active; see the token-training panel below.".to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-bpe-corpus-continuation".to_string())
            .spawn(move || {
                let result = training::continue_tokenized_training_from_model_cancellable(
                    &corpus_path,
                    model,
                    epochs,
                    learning_rate,
                    &cancellation,
                    |progress| {
                        let _ =
                            progress_sender.send(AppEvent::TokenCorpusTrainingProgress(progress));
                    },
                );
                let _ = sender.send(AppEvent::TokenCorpusTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_is_tokenized = false;
            self.corpus_training_is_supervised = false;
            self.corpus_training_cancel = None;
            self.token_training_status =
                format!("Could not start token corpus continuation: {error}");
            self.corpus_training_status = self.token_training_status.clone();
        }
    }

    fn spawn_token_projection_benchmark(&mut self) {
        if self.corpus_training_running
            || self.token_projection_benchmark_running
            || self.token_projection_cache_budget_benchmark_running
            || self.incremental_generation_benchmark_running
            || self.supervised_generation_evaluation_running
        {
            self.token_projection_benchmark_status =
                "Wait for the current training or benchmark/evaluation to finish.".into();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.token_projection_benchmark_status =
                "Load a compact BPE checkpoint before running this comparison.".into();
            return;
        };
        if model.tokenizer.is_none()
            || model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights
                == 0
        {
            self.token_projection_benchmark_status =
                "The active model has no seed-regenerated BPE tanh-RNN projections to compare."
                    .into();
            return;
        }
        self.token_projection_benchmark_running = true;
        self.token_projection_benchmark_report = None;
        self.token_projection_benchmark_status =
            "Measuring cached compact, dense-materialized, and eligible on-demand reconstruction paths on fixed synthetic token contexts…".into();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-bpe-projection-benchmark".to_string())
            .spawn(move || {
                let result = training::benchmark_seeded_tanh_rnn_projection_inference(&model, 8);
                let _ = sender.send(AppEvent::TokenProjectionBenchmark(result));
            })
        {
            self.token_projection_benchmark_running = false;
            self.token_projection_benchmark_status =
                format!("Could not start BPE projection benchmark: {error}");
        }
    }

    fn spawn_token_projection_cache_budget_benchmark(&mut self) {
        if self.corpus_training_running
            || self.token_projection_benchmark_running
            || self.token_projection_cache_budget_benchmark_running
            || self.incremental_generation_benchmark_running
            || self.supervised_generation_evaluation_running
        {
            self.token_projection_cache_budget_benchmark_status =
                "Wait for the current training, benchmark, or evaluation to finish.".into();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.token_projection_cache_budget_benchmark_status =
                "Train or load a compact BPE checkpoint before benchmarking cache budgets.".into();
            return;
        };
        if model.tokenizer.is_none()
            || model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights
                == 0
        {
            self.token_projection_cache_budget_benchmark_status =
                "The active model has no seed-regenerated BPE tanh-RNN projections.".into();
            return;
        }
        let budget_percent = self.token_projection_cache_budget_percent.min(100);
        let full_cache_bytes = model
            .seed_weight_storage_profile()
            .tanh_rnn_projection_dense_f32_equivalent_bytes;
        let budget_bytes = full_cache_bytes.saturating_mul(budget_percent) / 100;
        self.token_projection_cache_budget_benchmark_running = true;
        self.token_projection_cache_budget_benchmark_report = None;
        self.token_projection_cache_budget_sweep_report = None;
        self.token_projection_cache_budget_benchmark_status = format!(
            "Comparing a {budget_percent}% budget ({budget_bytes} B) with full-cache inference on fixed synthetic contexts…"
        );
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-projection-cache-budget-benchmark".to_string())
            .spawn(move || {
                let result =
                    training::benchmark_tanh_rnn_projection_cache_budget(&model, budget_bytes, 8);
                let _ = sender.send(AppEvent::TokenProjectionCacheBudgetBenchmark(result));
            })
        {
            self.token_projection_cache_budget_benchmark_running = false;
            self.token_projection_cache_budget_benchmark_status =
                format!("Could not start cache-budget benchmark: {error}");
        }
    }

    fn spawn_token_projection_cache_budget_sweep(&mut self) {
        if self.corpus_training_running
            || self.token_projection_benchmark_running
            || self.token_projection_cache_budget_benchmark_running
            || self.incremental_generation_benchmark_running
            || self.supervised_generation_evaluation_running
        {
            self.token_projection_cache_budget_benchmark_status =
                "Wait for the current training, benchmark, or evaluation to finish.".into();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.token_projection_cache_budget_benchmark_status =
                "Train or load a compact BPE checkpoint before sweeping cache budgets.".into();
            return;
        };
        if model.tokenizer.is_none()
            || model
                .seed_weight_storage_profile()
                .generated_tanh_rnn_projection_weights
                == 0
        {
            self.token_projection_cache_budget_benchmark_status =
                "The active model has no seed-regenerated BPE tanh-RNN projections.".into();
            return;
        }
        self.token_projection_cache_budget_benchmark_running = true;
        self.token_projection_cache_budget_benchmark_report = None;
        self.token_projection_cache_budget_sweep_report = None;
        self.token_projection_cache_budget_benchmark_status =
            "Sweeping 0%, 25%, 50%, 75%, and 100% cache budgets with one shared full-cache reference; each point is capped at eight passes…".into();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-projection-cache-budget-sweep".to_string())
            .spawn(move || {
                let result = training::benchmark_tanh_rnn_projection_cache_budget_sweep(&model, 8);
                let _ = sender.send(AppEvent::TokenProjectionCacheBudgetSweepBenchmark(result));
            })
        {
            self.token_projection_cache_budget_benchmark_running = false;
            self.token_projection_cache_budget_benchmark_status =
                format!("Could not start cache-budget sweep: {error}");
        }
    }

    fn spawn_incremental_generation_benchmark(&mut self) {
        if self.corpus_training_running
            || self.token_projection_benchmark_running
            || self.token_projection_cache_budget_benchmark_running
            || self.incremental_generation_benchmark_running
            || self.supervised_generation_evaluation_running
        {
            self.incremental_generation_benchmark_status =
                "Wait for the current training or benchmark/evaluation to finish.".into();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.incremental_generation_benchmark_status =
                "Train or load a BPE model before running this benchmark.".into();
            return;
        };
        if model.tokenizer.is_none() || model.recurrent.is_none() {
            self.incremental_generation_benchmark_status =
                "The active checkpoint is not a recurrent BPE token model.".into();
            return;
        }
        self.incremental_generation_benchmark_running = true;
        self.incremental_generation_benchmark_report = None;
        self.incremental_generation_benchmark_status =
            "Measuring full-prefix recomputation and incremental state reuse on fixed synthetic token traces…".into();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-incremental-generation-benchmark".to_string())
            .spawn(move || {
                let result = training::benchmark_incremental_tanh_rnn_generation(&model, 8);
                let _ = sender.send(AppEvent::IncrementalGenerationBenchmark(result));
            })
        {
            self.incremental_generation_benchmark_running = false;
            self.incremental_generation_benchmark_status =
                format!("Could not start incremental-generation benchmark: {error}");
        }
    }

    fn spawn_supervised_token_corpus_training(&mut self) {
        if self.corpus_training_running {
            self.supervised_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let path = self.supervised_jsonl_path.trim();
        if path.is_empty() {
            self.supervised_training_status =
                "Choose a supervised JSONL dataset file first.".to_string();
            return;
        }
        let seed_text = self
            .corpus_training_seed
            .trim()
            .strip_prefix("0x")
            .unwrap_or(self.corpus_training_seed.trim());
        let seed = match u64::from_str_radix(seed_text, 16) {
            Ok(seed) => seed,
            Err(_) => {
                self.supervised_training_status =
                    "Seed must be a hexadecimal u64, with or without 0x.".to_string();
                return;
            }
        };
        let config = training::TokenTrainingConfig {
            epochs: self.token_training_epochs,
            seed,
            learning_rate: self.token_training_learning_rate,
            context_length: self.token_training_context_length,
            vocabulary_size: self.token_training_vocabulary_size,
            min_pair_frequency: self.token_training_min_pair_frequency,
        };
        let projection_mode = if self.token_seeded_projection_enabled {
            training::TanhRnnProjectionMode::SeededLowRankResidual {
                residual_rank: self.token_seeded_projection_rank,
            }
        } else {
            training::TanhRnnProjectionMode::Dense
        };
        let dataset_path = PathBuf::from(path);
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = true;
        self.corpus_training_is_supervised = true;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.supervised_training_progress = None;
        self.supervised_training_report = None;
        self.supervised_generation_evaluation_report = None;
        self.supervised_generation_evaluation_status =
            "Training changed the active model; rerun free-generation evaluation on its test tail."
                .into();
        self.token_training_progress = None;
        self.token_training_report = None;
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.prediction_output.clear();
        self.supervised_training_status =
            "Fitting the BPE tokenizer on training conversations and training response-only targets…".to_string();
        self.token_training_status =
            "Supervised BPE training is active; see the prompt/response panel below.".to_string();
        self.corpus_training_status =
            "Supervised BPE training is active; see its response-only metrics panel.".to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-supervised-bpe-trainer".to_string())
            .spawn(move || {
                let result =
                    training::train_supervised_token_jsonl_with_projection_mode_cancellable(
                        &dataset_path,
                        config,
                        projection_mode,
                        &cancellation,
                        |update| {
                            let _ = progress_sender
                                .send(AppEvent::SupervisedTokenTrainingProgress(update));
                        },
                    );
                let _ = sender.send(AppEvent::SupervisedTokenTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_is_tokenized = false;
            self.corpus_training_is_supervised = false;
            self.corpus_training_cancel = None;
            self.supervised_training_status =
                format!("Could not start supervised trainer: {error}");
            self.corpus_training_status = self.supervised_training_status.clone();
        }
    }

    fn spawn_supervised_token_corpus_continuation(&mut self) {
        if self.corpus_training_running {
            self.supervised_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.supervised_training_status =
                "Train or load a BPE checkpoint before supervised continuation.".to_string();
            return;
        };
        if model.tokenizer.is_none() {
            self.supervised_training_status =
                "Supervised token continuation requires an active BPE checkpoint.".to_string();
            return;
        }
        let path = self.supervised_jsonl_path.trim();
        if path.is_empty() {
            self.supervised_training_status =
                "Choose a supervised JSONL dataset file first.".to_string();
            return;
        }
        let dataset_path = PathBuf::from(path);
        let epochs = self.token_training_epochs;
        let learning_rate = self.token_training_learning_rate;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = true;
        self.corpus_training_is_supervised = true;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.supervised_training_progress = None;
        self.supervised_training_report = None;
        self.supervised_generation_evaluation_report = None;
        self.supervised_generation_evaluation_status =
            "Training changed the active model; rerun free-generation evaluation on its test tail."
                .into();
        self.token_training_progress = None;
        self.token_training_report = None;
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.prediction_output.clear();
        self.supervised_training_status =
            "Continuing the loaded BPE checkpoint with assistant-response-only loss…".to_string();
        self.token_training_status =
            "Supervised BPE continuation is active; see the prompt/response panel below."
                .to_string();
        self.corpus_training_status =
            "Supervised BPE continuation is active; see its response-only metrics panel."
                .to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-supervised-bpe-continuation".to_string())
            .spawn(move || {
                let result = training::continue_supervised_token_jsonl_from_model_cancellable(
                    &dataset_path,
                    model,
                    epochs,
                    learning_rate,
                    &cancellation,
                    |update| {
                        let _ =
                            progress_sender.send(AppEvent::SupervisedTokenTrainingProgress(update));
                    },
                );
                let _ = sender.send(AppEvent::SupervisedTokenTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_is_tokenized = false;
            self.corpus_training_is_supervised = false;
            self.corpus_training_cancel = None;
            self.supervised_training_status =
                format!("Could not start supervised continuation: {error}");
            self.corpus_training_status = self.supervised_training_status.clone();
        }
    }

    fn spawn_supervised_generation_evaluation(&mut self) {
        if self.corpus_training_running
            || self.token_projection_benchmark_running
            || self.token_projection_cache_budget_benchmark_running
            || self.incremental_generation_benchmark_running
            || self.supervised_generation_evaluation_running
        {
            self.supervised_generation_evaluation_status =
                "Wait for the current training, benchmark, or evaluation to finish.".into();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.supervised_generation_evaluation_status =
                "Train or load a BPE checkpoint before generating test-tail responses.".into();
            return;
        };
        if model.tokenizer.is_none() || model.recurrent.is_none() {
            self.supervised_generation_evaluation_status =
                "Free-generation evaluation requires an active BPE recurrent checkpoint.".into();
            return;
        }
        let dataset_path = self.supervised_jsonl_path.trim();
        if dataset_path.is_empty() {
            self.supervised_generation_evaluation_status =
                "Choose the held-out JSONL evaluation file first.".into();
            return;
        }
        let dataset_path = PathBuf::from(dataset_path);
        let sampling_seed = model.seed ^ 0x4556_414c_5f54_4553;
        self.supervised_generation_evaluation_running = true;
        self.supervised_generation_evaluation_report = None;
        self.supervised_generation_evaluation_status =
            "Generating on up to 32 evenly spaced assistant turns from the chronological test tail…".into();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-supervised-generation-eval".to_string())
            .spawn(move || {
                let result = training::evaluate_supervised_token_generation_on_test_tail(
                    &dataset_path,
                    &model,
                    128,
                    0.8,
                    sampling_seed,
                );
                let _ = sender.send(AppEvent::SupervisedTokenGenerationEvaluation(Box::new(
                    result,
                )));
            })
        {
            self.supervised_generation_evaluation_running = false;
            self.supervised_generation_evaluation_status =
                format!("Could not start held-out response generation: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn choose_supervised_jsonl(&mut self) {
        self.supervised_training_status = "Opening Android document picker…".into();
        self.begin_android_picker(
            AndroidPickerAction::SupervisedJsonlFile,
            android_picker::PickerRequest {
                mode: android_picker::MODE_FILE,
                mime_types: "text/*,application/json,application/x-ndjson,*/*".into(),
                allow_multiple: false,
                title: "Choose a bounded supervised conversation JSONL file".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_supervised_jsonl(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Choose a supervised conversation/code JSONL file")
            .add_filter("JSON Lines dataset", &["jsonl"])
            .pick_file()
        {
            self.supervised_jsonl_path = path.to_string_lossy().into_owned();
            self.supervised_training_status =
                "Supervised JSONL selected; training will validate schema and bounds before fitting.".into();
        }
    }

    fn spawn_two_phase_training(&mut self) {
        if self.corpus_training_running {
            self.corpus_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.corpus_training_status = "Enter the corpus path first.".to_string();
            return;
        }
        let Some(runnable_architecture) = self.architecture_draft.runnable_architecture() else {
            self.corpus_training_status = "Staged training is unavailable for this design: use Character embedding → 1–8 ordered recurrence blocks (including ROSA) → Seeded ternary readout. SuLoRA may appear once after a recurrence block so later blocks consume it; legacy seeded and MoSLoRA adapters remain post-stack, and SuLoRA is terminal when placed after another adapter. Unsupported included layers are not silently ignored.".to_string();
            return;
        };
        let embedding_dim = runnable_architecture.embedding_dim;
        let hidden_dim = runnable_architecture.hidden_dim;
        let readout_rank = runnable_architecture.readout_rank;
        if self.two_phase_seeded_rnn_projection_enabled
            && !runnable_architecture
                .mixer_kinds
                .contains(&architecture::RunnableMixerKind::TanhRnn)
        {
            self.corpus_training_status =
                "The seeded projection experiment requires at least one tanh-RNN block; no Chimera layers were changed.".into();
            return;
        }
        let seed_text = self
            .corpus_training_seed
            .trim()
            .strip_prefix("0x")
            .unwrap_or(self.corpus_training_seed.trim());
        let seed = match u64::from_str_radix(seed_text, 16) {
            Ok(seed) => seed,
            Err(_) => {
                self.corpus_training_status =
                    "Seed must be a hexadecimal u64, with or without 0x.".to_string();
                return;
            }
        };
        let corpus_path = PathBuf::from(path);
        let config = training::TwoPhaseTrainingConfig {
            seed,
            warmup_epochs: self.corpus_training_epochs,
            context_length: self.corpus_training_context_length,
            learning_rate: self.corpus_training_learning_rate,
            evolve_seed: self.two_phase_evolve_seed,
            evolution_candidates: self.two_phase_evolution_candidates,
            epochs_per_evolution_candidate: self.two_phase_evolution_epochs,
        };
        let recurrent_architecture =
            training::RecurrentCompositionConfig::from(&runnable_architecture);
        let projection_mode = if self.two_phase_seeded_rnn_projection_enabled {
            training::TanhRnnProjectionMode::SeededLowRankResidual {
                residual_rank: self.two_phase_seeded_rnn_residual_rank,
            }
        } else {
            training::TanhRnnProjectionMode::Dense
        };
        let projection_description = match projection_mode {
            training::TanhRnnProjectionMode::Dense => "dense tanh-RNN projections".to_string(),
            training::TanhRnnProjectionMode::SeededLowRankResidual { residual_rank } => format!(
                "seed-regenerated tanh-RNN projections with rank-{residual_rank} trainable residual"
            ),
        };
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = false;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.token_training_progress = None;
        self.token_training_report = None;
        self.two_phase_report = None;
        self.prediction_output.clear();
        let adapter_status = runnable_architecture
            .adapter_order
            .iter()
            .filter(|kind| {
                !(**kind == architecture::PostStackAdapterKind::SuLora
                    && runnable_architecture.sulora_stack_position.is_some())
            })
            .map(|kind| match kind {
                architecture::PostStackAdapterKind::SeededLegacy => {
                    let config = runnable_architecture
                        .adapter
                        .expect("configured seeded adapter");
                    format!(
                        "{} {}×rank-{}",
                        kind.label(),
                        config.seed_count,
                        config.rank
                    )
                }
                architecture::PostStackAdapterKind::Rosa => format!(
                    "{} tau={:.4}",
                    kind.label(),
                    runnable_architecture.rosa_input_gradient_tau_micros as f32 / 1_000_000.0
                ),
                architecture::PostStackAdapterKind::MosLora => {
                    let config = runnable_architecture
                        .moslora_adapter
                        .expect("configured MoSLoRA adapter");
                    format!(
                        "{} rank-{} alpha-{}",
                        kind.label(),
                        config.rank,
                        config.alpha
                    )
                }
                architecture::PostStackAdapterKind::SuLora => {
                    let config = runnable_architecture
                        .sulora_adapter
                        .expect("configured SuLoRA adapter");
                    format!(
                        "{} rank-{} experts-{} alpha-{}",
                        kind.label(),
                        config.rank,
                        config.expert_count,
                        config.alpha
                    )
                }
            })
            .collect::<Vec<_>>()
            .join(" → ");
        let adapter_status = if adapter_status.is_empty() {
            String::new()
        } else {
            format!(" followed by adapters [{adapter_status}]")
        };
        let mut mixer_labels = runnable_architecture
            .mixer_kinds
            .iter()
            .map(|kind| match kind {
                architecture::RunnableMixerKind::TanhRnn => "tanh-RNN".to_string(),
                architecture::RunnableMixerKind::StateMatrix => "Chimera State Matrix".to_string(),
                architecture::RunnableMixerKind::LivConvolution => "LIV convolution".to_string(),
                architecture::RunnableMixerKind::TttE2eHiddenState => {
                    "TTT-E2E Hidden State".to_string()
                }
                architecture::RunnableMixerKind::GatedDeltaNet => "Gated DeltaNet".to_string(),
                architecture::RunnableMixerKind::Rosa => "ROSA recurrence".to_string(),
                architecture::RunnableMixerKind::JepaPredictor => {
                    "JEPA latent predictor".to_string()
                }
            })
            .collect::<Vec<_>>();
        if let Some(position) = runnable_architecture.sulora_stack_position {
            mixer_labels.insert(position, format!("SuLoRA (after block {position})"));
        }
        let mixer_label = mixer_labels.join(" → ");
        self.corpus_training_status = format!(
            "Starting bounded 70/15/15 BPTT warmup with {embedding_dim}-D embeddings, {hidden_dim}-wide recurrence {mixer_label}{adapter_status}, readout rank {readout_rank}, and {projection_description}; optional seed evolution will retain this shape…"
        );
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-two-phase-trainer".to_string())
            .spawn(move || {
                let result = training::run_two_phase_pretraining_with_composition_and_projection_mode_cancellable(
                    &corpus_path,
                    config,
                    recurrent_architecture,
                    projection_mode,
                    &cancellation,
                    |update| {
                        let _ = progress_sender.send(AppEvent::TwoPhaseProgress(update));
                    },
                );
                let _ = sender.send(AppEvent::TwoPhaseTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_cancel = None;
            self.corpus_training_status = format!("Could not start two-phase trainer: {error}");
        }
    }

    fn spawn_corpus_continuation(&mut self) {
        if self.corpus_training_running {
            self.corpus_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.corpus_training_status =
                "Train or load a procedural model before continuing.".to_string();
            return;
        };
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.corpus_training_status = "Enter the local corpus path first.".to_string();
            return;
        }
        let corpus_path = PathBuf::from(path);
        let epochs = self.corpus_training_epochs;
        let learning_rate = self.corpus_training_learning_rate;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = false;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.corpus_training_progress = None;
        self.corpus_training_report = None;
        self.token_training_progress = None;
        self.token_training_report = None;
        self.prediction_output.clear();
        self.corpus_training_status =
            "Continuing the current model from its learned parameters…".to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-corpus-continuation".to_string())
            .spawn(move || {
                let result = training::continue_training_from_model_cancellable(
                    &corpus_path,
                    model,
                    epochs,
                    learning_rate,
                    &cancellation,
                    |progress| {
                        let _ = progress_sender.send(AppEvent::CorpusTrainingProgress(progress));
                    },
                );
                let _ = sender.send(AppEvent::CorpusTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_cancel = None;
            self.corpus_training_status = format!("Could not start corpus continuation: {error}");
        }
    }

    fn append_paired_media_entry(
        &mut self,
        entry: training::PairedMediaManifestEntry,
    ) -> Result<(), String> {
        let mut candidate = self.paired_media_dataset.clone();
        candidate.push(entry);
        training::validate_paired_media_manifest_entries(&candidate)?;
        self.paired_media_dataset = candidate;
        self.paired_media_dataset_status = format!(
            "{} validated pair(s) in the editor. Save the compatible JSONL manifest when ready.",
            self.paired_media_dataset.len()
        );
        Ok(())
    }

    fn remove_paired_media_entry(&mut self, index: usize) -> bool {
        if index >= self.paired_media_dataset.len() {
            return false;
        }
        self.paired_media_dataset.remove(index);
        self.paired_media_dataset_status = format!(
            "Removed pair {} · {} pair(s) remain.",
            index + 1,
            self.paired_media_dataset.len()
        );
        true
    }

    fn move_paired_media_entry(&mut self, index: usize, offset: isize) -> bool {
        let Some(destination) = index.checked_add_signed(offset) else {
            return false;
        };
        if index >= self.paired_media_dataset.len()
            || destination >= self.paired_media_dataset.len()
        {
            return false;
        }
        self.paired_media_dataset.swap(index, destination);
        self.paired_media_dataset_status =
            format!("Moved pair {} to position {}.", index + 1, destination + 1);
        true
    }

    fn append_paired_media_part(&mut self, pair_index: usize, path: PathBuf) -> Result<(), String> {
        let Some(entry) = self.paired_media_dataset.get(pair_index) else {
            return Err("The selected example no longer exists.".into());
        };
        if entry.media_paths.len() >= training::MAX_MEDIA_PARTS_PER_EXAMPLE {
            return Err(format!(
                "An example can contain at most {} media parts.",
                training::MAX_MEDIA_PARTS_PER_EXAMPLE
            ));
        }
        let mut candidate = self.paired_media_dataset.clone();
        candidate[pair_index].media_paths.push(path);
        training::validate_paired_media_manifest_entries(&candidate)?;
        self.paired_media_dataset = candidate;
        self.paired_media_dataset_status = format!(
            "Added media part to example {} · {} ordered part(s).",
            pair_index + 1,
            self.paired_media_dataset[pair_index].media_paths.len()
        );
        Ok(())
    }

    fn remove_paired_media_part(&mut self, pair_index: usize, part_index: usize) -> bool {
        let Some(entry) = self.paired_media_dataset.get_mut(pair_index) else {
            return false;
        };
        if entry.media_paths.len() <= 1 || part_index >= entry.media_paths.len() {
            return false;
        }
        entry.media_paths.remove(part_index);
        self.paired_media_dataset_status = format!(
            "Removed media part {} from example {}.",
            part_index + 1,
            pair_index + 1
        );
        true
    }

    fn move_paired_media_part(
        &mut self,
        pair_index: usize,
        part_index: usize,
        offset: isize,
    ) -> bool {
        let Some(destination) = part_index.checked_add_signed(offset) else {
            return false;
        };
        let Some(entry) = self.paired_media_dataset.get_mut(pair_index) else {
            return false;
        };
        if part_index >= entry.media_paths.len() || destination >= entry.media_paths.len() {
            return false;
        }
        entry.media_paths.swap(part_index, destination);
        self.paired_media_dataset_status = format!(
            "Moved media part {} to position {} in example {}.",
            part_index + 1,
            destination + 1,
            pair_index + 1
        );
        true
    }

    #[cfg(target_os = "android")]
    fn choose_paired_media_dataset_root(&mut self) {
        self.paired_media_dataset_status = "Opening Android folder picker; selected files will be copied into app-private storage…".into();
        self.begin_android_picker(
            AndroidPickerAction::DatasetRoot,
            android_picker::PickerRequest {
                mode: android_picker::MODE_TREE,
                mime_types: "*/*".into(),
                allow_multiple: false,
                title: "Choose the folder containing paired-media files".into(),
                suggested_name: String::new(),
                destination_directory: String::new(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_paired_media_dataset_root(&mut self) {
        let Some(root) = rfd::FileDialog::new()
            .set_title("Choose the folder containing paired-media files")
            .pick_folder()
        else {
            return;
        };
        let root = match root.canonicalize() {
            Ok(root) => root,
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not resolve dataset folder: {error}");
                return;
            }
        };
        if self.paired_media_dataset.iter().any(|entry| {
            entry
                .media_paths
                .iter()
                .any(|path| !path.starts_with(&root))
        }) {
            self.paired_media_dataset_status =
                "The selected folder does not contain every current media file; the dataset folder was not changed.".into();
            return;
        }
        self.paired_media_dataset_root = root.to_string_lossy().into_owned();
        self.paired_media_dataset_status = format!(
            "Dataset folder set to {}. Media remains in place and must stay inside this folder.",
            self.paired_media_dataset_root
        );
    }

    fn load_paired_media_dataset_from_path(&mut self, path: &std::path::Path) {
        match training::read_paired_media_manifest_entries(path) {
            Ok(entries) => {
                let Some(root) = path.parent().and_then(|parent| parent.canonicalize().ok()) else {
                    self.paired_media_dataset_status =
                        "Could not resolve the manifest's containing folder.".into();
                    return;
                };
                self.paired_media_dataset_root = root.to_string_lossy().into_owned();
                self.paired_media_manifest_path = path.to_string_lossy().into_owned();
                self.paired_media_dataset = entries;
                self.paired_media_dataset_status = format!(
                    "Loaded {} pair(s) from the bounded JSONL manifest. Media decoding is checked again when a pair is trained.",
                    self.paired_media_dataset.len()
                );
            }
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not load dataset manifest: {error}");
            }
        }
    }

    #[cfg(target_os = "android")]
    fn choose_and_load_paired_media_manifest(&mut self) {
        self.paired_media_dataset_status = "Opening Android document picker…".into();
        self.begin_android_picker(
            AndroidPickerAction::LoadManifest,
            android_picker::PickerRequest {
                mode: android_picker::MODE_FILE,
                mime_types: "application/json,application/*,text/*,*/*".into(),
                allow_multiple: false,
                title: "Open paired-media JSONL manifest".into(),
                suggested_name: String::new(),
                destination_directory: self.paired_media_dataset_root.clone(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_and_load_paired_media_manifest(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Open paired-media JSONL manifest")
            .add_filter("JSON Lines manifest", &["jsonl"]);
        if !self.paired_media_dataset_root.trim().is_empty() {
            dialog = dialog.set_directory(self.paired_media_dataset_root.trim());
        }
        if let Some(path) = dialog.pick_file() {
            self.load_paired_media_dataset_from_path(&path);
        }
    }

    #[cfg(target_os = "android")]
    fn choose_and_save_paired_media_manifest(&mut self) {
        let payload = match self.paired_media_manifest_jsonl() {
            Ok(payload) => payload,
            Err(error) => {
                self.paired_media_dataset_status = error;
                return;
            }
        };
        self.paired_media_dataset_status =
            "Opening Android document provider to export the JSONL manifest…".into();
        self.begin_android_picker(
            AndroidPickerAction::SaveManifest,
            android_picker::PickerRequest {
                mode: android_picker::MODE_SAVE,
                mime_types: "application/json".into(),
                allow_multiple: false,
                title: "Save paired-media JSONL manifest".into(),
                suggested_name: "paired-media.jsonl".into(),
                destination_directory: self.paired_media_dataset_root.clone(),
                save_payload: payload,
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_and_save_paired_media_manifest(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save paired-media JSONL manifest")
            .add_filter("JSON Lines manifest", &["jsonl"])
            .set_file_name("paired-media.jsonl");
        if !self.paired_media_dataset_root.trim().is_empty() {
            dialog = dialog.set_directory(self.paired_media_dataset_root.trim());
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        match training::save_paired_media_manifest(&path, &self.paired_media_dataset) {
            Ok(()) => {
                let parent = path
                    .parent()
                    .and_then(|parent| parent.canonicalize().ok())
                    .unwrap_or_default();
                self.paired_media_dataset_root = parent.to_string_lossy().into_owned();
                self.paired_media_manifest_path = path.to_string_lossy().into_owned();
                self.paired_media_dataset_status = format!(
                    "Saved {} pair(s) in compatible JSONL format; media files were not copied.",
                    self.paired_media_dataset.len()
                );
            }
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not save dataset manifest: {error}");
            }
        }
    }

    #[cfg(target_os = "android")]
    fn choose_and_add_paired_media(&mut self) {
        if self.paired_media_entry_validation_running {
            return;
        }
        if self.paired_media_dataset_root.trim().is_empty() {
            self.paired_media_dataset_status =
                "Choose and stage the dataset folder first; media must remain inside it.".into();
            return;
        }
        let root = match PathBuf::from(self.paired_media_dataset_root.trim()).canonicalize() {
            Ok(root) => root,
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not resolve dataset folder: {error}");
                return;
            }
        };
        let mut candidate = self.paired_media_dataset.clone();
        candidate.push(training::PairedMediaManifestEntry {
            media_paths: Vec::new(),
            prompt: self.paired_media_prompt.clone(),
            target: self.paired_media_target.clone(),
        });
        if let Err(error) = training::validate_paired_media_manifest_entries(&candidate) {
            self.paired_media_dataset_status = error;
            return;
        }
        self.paired_media_dataset_status =
            "Opening Android picker; imported media is staged locally but will not be trained here until the Android decoder is implemented…".into();
        self.begin_android_picker(
            AndroidPickerAction::AddMedia,
            android_picker::PickerRequest {
                mode: android_picker::MODE_FILES,
                mime_types: "image/*,audio/*,video/*".into(),
                allow_multiple: true,
                title: "Select one or more image, audio, or video files".into(),
                suggested_name: String::new(),
                destination_directory: root.to_string_lossy().into_owned(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_and_add_paired_media(&mut self) {
        if self.paired_media_entry_validation_running {
            return;
        }
        if self.paired_media_dataset_root.trim().is_empty() {
            self.paired_media_dataset_status =
                "Choose the dataset folder first; media must remain inside it.".into();
            return;
        }
        let root = match std::path::Path::new(self.paired_media_dataset_root.trim()).canonicalize()
        {
            Ok(root) => root,
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not resolve dataset folder: {error}");
                return;
            }
        };
        let entry = training::PairedMediaManifestEntry {
            media_paths: Vec::new(),
            prompt: self.paired_media_prompt.clone(),
            target: self.paired_media_target.clone(),
        };
        let mut candidate = self.paired_media_dataset.clone();
        candidate.push(entry.clone());
        if let Err(error) = training::validate_paired_media_manifest_entries(&candidate) {
            self.paired_media_dataset_status = error;
            return;
        }
        let Some(media_path) = rfd::FileDialog::new()
            .set_title("Select one or more image, audio, or video files")
            .set_directory(&root)
            .add_filter(
                "Supported media",
                &[
                    "png", "jpg", "jpeg", "bmp", "wav", "mp3", "flac", "ogg", "opus", "m4a", "aac",
                    "aif", "aiff", "wma", "mp4", "m4v", "mov", "mkv", "webm", "avi", "mpeg", "mpg",
                    "wmv",
                ],
            )
            .pick_files()
        else {
            return;
        };
        let mut entry = entry;
        if media_path.is_empty() {
            return;
        }
        entry.media_paths = media_path;
        self.paired_media_entry_validation_running = true;
        self.paired_media_dataset_status =
            "Checking every selected file with the bounded local decoder before adding the example…".into();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-paired-media-draft-validator".into())
            .spawn(move || {
                let result = training::validate_paired_media_draft_entry(entry, &root);
                let _ = sender.send(AppEvent::PairedMediaDraftEntryValidated(result));
            })
        {
            self.paired_media_entry_validation_running = false;
            self.paired_media_dataset_status = format!("Could not start media validation: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn choose_and_add_paired_media_part(&mut self, pair_index: usize) {
        if self.paired_media_entry_validation_running {
            return;
        }
        let Some(entry) = self.paired_media_dataset.get(pair_index) else {
            return;
        };
        if entry.media_paths.len() >= training::MAX_MEDIA_PARTS_PER_EXAMPLE {
            self.paired_media_dataset_status = format!(
                "An example can contain at most {} media parts.",
                training::MAX_MEDIA_PARTS_PER_EXAMPLE
            );
            return;
        }
        let root = match PathBuf::from(self.paired_media_dataset_root.trim()).canonicalize() {
            Ok(root) => root,
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not resolve dataset folder: {error}");
                return;
            }
        };
        self.paired_media_dataset_status = format!(
            "Opening Android picker; the new part will be staged locally but not decoded or trained on this platform for example {}…",
            pair_index + 1
        );
        self.begin_android_picker(
            AndroidPickerAction::AddMediaPart { pair_index },
            android_picker::PickerRequest {
                mode: android_picker::MODE_FILE,
                mime_types: "image/*,audio/*,video/*".into(),
                allow_multiple: false,
                title: "Select another media part for this example".into(),
                suggested_name: String::new(),
                destination_directory: root.to_string_lossy().into_owned(),
                save_payload: String::new(),
                backup_path: String::new(),
            },
        );
    }

    #[cfg(not(target_os = "android"))]
    fn choose_and_add_paired_media_part(&mut self, pair_index: usize) {
        if self.paired_media_entry_validation_running {
            return;
        }
        let Some(entry) = self.paired_media_dataset.get(pair_index) else {
            return;
        };
        if entry.media_paths.len() >= training::MAX_MEDIA_PARTS_PER_EXAMPLE {
            self.paired_media_dataset_status = format!(
                "An example can contain at most {} media parts.",
                training::MAX_MEDIA_PARTS_PER_EXAMPLE
            );
            return;
        }
        let mut candidate_entry = entry.clone();
        let root = match std::path::Path::new(self.paired_media_dataset_root.trim()).canonicalize()
        {
            Ok(root) => root,
            Err(error) => {
                self.paired_media_dataset_status =
                    format!("Could not resolve dataset folder: {error}");
                return;
            }
        };
        let Some(path) = rfd::FileDialog::new()
            .set_title("Select another media part for this example")
            .set_directory(&root)
            .add_filter(
                "Supported media",
                &[
                    "png", "jpg", "jpeg", "bmp", "wav", "mp3", "flac", "ogg", "opus", "m4a", "aac",
                    "aif", "aiff", "wma", "mp4", "m4v", "mov", "mkv", "webm", "avi", "mpeg", "mpg",
                    "wmv",
                ],
            )
            .pick_file()
        else {
            return;
        };
        self.paired_media_entry_validation_running = true;
        self.paired_media_dataset_status = format!(
            "Checking the new media part for example {} with the bounded local decoder…",
            pair_index + 1
        );
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-paired-media-part-validator".into())
            .spawn(move || {
                candidate_entry.media_paths.push(path);
                let result = training::validate_paired_media_draft_entry(candidate_entry, &root)
                    .map(|entry| entry.media_paths.last().cloned().unwrap_or_default());
                let _ = sender.send(AppEvent::PairedMediaPartValidated { pair_index, result });
            })
        {
            self.paired_media_entry_validation_running = false;
            self.paired_media_dataset_status = format!("Could not start media validation: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn spawn_paired_media_dataset_training(&mut self) {
        if self.corpus_training_running {
            self.paired_media_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        self.paired_media_training_status = "Paired-media training is not available on Android in this build because the media decoder depends on desktop ffmpeg/ffprobe.".into();
    }

    #[cfg(not(target_os = "android"))]
    fn spawn_paired_media_dataset_training(&mut self) {
        if self.corpus_training_running {
            self.paired_media_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.paired_media_training_status =
                "Train or load a recurrent model in Training Studio first.".into();
            return;
        };
        if model.recurrent.is_none() {
            self.paired_media_training_status =
                "Paired-media training requires a recurrent checkpoint; no text-only fallback is used.".into();
            return;
        }
        let root = self.paired_media_dataset_root.trim();
        if root.is_empty() {
            self.paired_media_training_status =
                "Choose a dataset folder or open a manifest before training the editor dataset."
                    .into();
            return;
        }
        if let Err(error) =
            training::validate_paired_media_manifest_entries(&self.paired_media_dataset)
        {
            self.paired_media_training_status = error;
            return;
        }
        let entries = self.paired_media_dataset.clone();
        let root = PathBuf::from(root);
        let epochs = self.corpus_training_epochs;
        let learning_rate = self.corpus_training_learning_rate;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = false;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.paired_media_training_report = None;
        self.prediction_output.clear();
        self.paired_media_training_status =
            "Decoding and projecting each editor pair, then training the existing media-conditioned recurrent path…".into();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-paired-media-editor-trainer".into())
            .spawn(move || {
                let result = training::train_paired_media_entries_cancellable(
                    model,
                    &entries,
                    &root,
                    epochs,
                    learning_rate,
                    &cancellation,
                    |progress| {
                        let _ = progress_sender.send(AppEvent::PairedMediaProgress(progress));
                    },
                );
                let _ = sender.send(AppEvent::PairedMediaTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_cancel = None;
            self.paired_media_training_status =
                format!("Could not start paired-media trainer: {error}");
        }
    }

    #[cfg(target_os = "android")]
    fn spawn_paired_media_training(&mut self) {
        self.paired_media_training_status = "Paired-media training is not available on Android in this build because the media decoder depends on desktop ffmpeg/ffprobe.".into();
    }

    #[cfg(not(target_os = "android"))]
    fn spawn_paired_media_training(&mut self) {
        if self.corpus_training_running {
            self.paired_media_training_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.paired_media_training_status =
                "Train or load a recurrent model in Training Studio first.".to_string();
            return;
        };
        if model.recurrent.is_none() {
            self.paired_media_training_status =
                "Paired-media training requires a recurrent checkpoint; no text-only fallback is used.".to_string();
            return;
        }
        let manifest_path = self.paired_media_manifest_path.trim();
        if manifest_path.is_empty() {
            self.paired_media_training_status = "Enter the JSONL pair-manifest path first.".into();
            return;
        }
        let manifest_path = PathBuf::from(manifest_path);
        let epochs = self.corpus_training_epochs;
        let learning_rate = self.corpus_training_learning_rate;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = false;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.paired_media_training_report = None;
        self.prediction_output.clear();
        self.paired_media_training_status =
            "Reading the bounded JSONL manifest, decoding local media, and training the paired recurrent path…".into();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-paired-media-trainer".into())
            .spawn(move || {
                let result = training::train_paired_media_text_cancellable(
                    model,
                    &manifest_path,
                    epochs,
                    learning_rate,
                    &cancellation,
                    |progress| {
                        let _ = progress_sender.send(AppEvent::PairedMediaProgress(progress));
                    },
                );
                let _ = sender.send(AppEvent::PairedMediaTraining(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_cancel = None;
            self.paired_media_training_status =
                format!("Could not start paired-media trainer: {error}");
        }
    }

    fn spawn_seed_optimizer_comparison(&mut self) {
        if self.corpus_training_running {
            self.seed_optimizer_status = TRAINING_ALREADY_RUNNING.to_string();
            return;
        }
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.seed_optimizer_status = "Enter the local corpus path first.".to_string();
            return;
        }
        let seed_text = self
            .corpus_training_seed
            .trim()
            .strip_prefix("0x")
            .unwrap_or(self.corpus_training_seed.trim());
        let seed = match u64::from_str_radix(seed_text, 16) {
            Ok(seed) => seed,
            Err(_) => {
                self.seed_optimizer_status =
                    "Seed must be a hexadecimal u64, with or without 0x.".to_string();
                return;
            }
        };
        let corpus_path = PathBuf::from(path);
        let candidates_per_optimizer = self.seed_optimizer_candidates;
        let epochs_per_candidate = self.seed_optimizer_epochs_per_candidate;
        let learning_rate = self.corpus_training_learning_rate;
        let context_length = self.corpus_training_context_length;
        let cancellation = Arc::new(AtomicBool::new(false));
        self.corpus_training_running = true;
        self.corpus_training_is_tokenized = false;
        self.corpus_training_is_supervised = false;
        self.corpus_training_cancel = Some(Arc::clone(&cancellation));
        self.corpus_training_progress = None;
        self.seed_optimizer_comparison = None;
        self.corpus_training_status =
            "Seed-optimizer comparison running below; the active harness model is unchanged."
                .to_string();
        self.seed_optimizer_status =
            "Training a fixed-seed baseline, then comparing SPSA and evolutionary seed updates…"
                .to_string();
        let sender = self.event_sender.clone();
        let progress_sender = sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-seed-optimizer-comparison".to_string())
            .spawn(move || {
                let result = training::compare_seed_optimizers_on_corpus(
                    &corpus_path,
                    training::SeedOptimizerComparisonConfig {
                        initial_seed: seed,
                        candidates_per_optimizer,
                        epochs_per_candidate,
                        learning_rate,
                        context_length,
                    },
                    &cancellation,
                    |status| {
                        let _ = progress_sender.send(AppEvent::SeedOptimizerProgress(status));
                    },
                );
                let _ = sender.send(AppEvent::SeedOptimizerComparison(Box::new(result)));
            })
        {
            self.corpus_training_running = false;
            self.corpus_training_cancel = None;
            self.seed_optimizer_status = format!("Could not start seed comparison: {error}");
        }
    }

    fn adopt_seed_optimizer_model(&mut self, choice: SeedOptimizerChoice) {
        let Some(report) = &self.seed_optimizer_comparison else {
            self.seed_optimizer_status =
                "Run the seed comparison before selecting a result.".to_string();
            return;
        };
        let (name, model, evaluation) = match choice {
            SeedOptimizerChoice::Spsa => (
                "SPSA-style seed search",
                report.spsa.best_model.clone(),
                report.spsa.best.clone(),
            ),
            SeedOptimizerChoice::Evolutionary => (
                "evolutionary seed search",
                report.evolutionary.best_model.clone(),
                report.evolutionary.best.clone(),
            ),
        };
        self.trained_model = Some(model);
        self.corpus_training_report = None;
        self.corpus_training_progress = None;
        self.prediction_output.clear();
        self.corpus_training_status = format!(
            "Installed {name} candidate · seed {:016x} · selection-validation search loss {:.3}. Pin the previous model first if you want a one-click rollback.",
            evaluation.seed, evaluation.validation_loss
        );
        self.seed_optimizer_status = format!(
            "Installed {name} result into the active harness model; the comparison results remain visible."
        );
    }

    fn request_corpus_training_cancel(&mut self) {
        let Some(cancellation) = &self.corpus_training_cancel else {
            self.corpus_training_status = "No active training run can be cancelled.".to_string();
            return;
        };
        cancellation.store(true, Ordering::Relaxed);
        let status =
            "Cancellation requested; the active training epoch will finish before stopping."
                .to_string();
        if self.corpus_training_is_supervised {
            self.supervised_training_status = status.clone();
        } else if self.corpus_training_is_tokenized {
            self.token_training_status = status.clone();
        } else {
            self.corpus_training_status = status.clone();
        }
        if self.seed_optimizer_comparison.is_none() {
            self.seed_optimizer_status = status;
        }
    }

    fn save_training_checkpoint(&mut self) {
        let Some(model) = &self.trained_model else {
            self.checkpoint_status =
                "Train or load a model before saving a checkpoint.".to_string();
            return;
        };
        let path = self.checkpoint_path.trim();
        if path.is_empty() {
            self.checkpoint_status = "Enter a checkpoint file path first.".to_string();
            return;
        }
        self.checkpoint_status = match training::save_checkpoint(&PathBuf::from(path), model) {
            Ok(()) => format!("Saved validated model checkpoint to {path}"),
            Err(error) => error,
        };
    }

    fn load_training_checkpoint(&mut self) {
        let path = self.checkpoint_path.trim();
        if path.is_empty() {
            self.checkpoint_status = "Enter a checkpoint file path first.".to_string();
            return;
        }
        match training::load_checkpoint(&PathBuf::from(path)) {
            Ok(model) => {
                let context_unit = if model.tokenizer.is_some() {
                    "tokens"
                } else {
                    "chars"
                };
                self.checkpoint_status = format!(
                    "Loaded {} · seed {:016x} · vocab {} · context {} {context_unit} / {} buckets · rank {} · {} learned scalar parameters",
                    model.architecture_label(),
                    model.seed,
                    model.vocabulary.len(),
                    model.context_length,
                    model.context_buckets,
                    model.rank,
                    model.parameter_count()
                );
                self.trained_model = Some(model);
                self.corpus_training_report = None;
                self.corpus_training_progress = None;
                self.prediction_output.clear();
            }
            Err(error) => self.checkpoint_status = error,
        }
    }

    fn save_persistent_model_snapshot(&mut self) {
        if self.corpus_training_running {
            self.persistent_pin_status =
                "Wait for training to finish before saving a persistent snapshot.".to_string();
            return;
        }
        let Some(model) = &self.trained_model else {
            self.persistent_pin_status = "Train or load a model before saving a snapshot.".into();
            return;
        };
        let base_path = self.persistent_pin_path.trim();
        if base_path.is_empty() {
            self.persistent_pin_status = "Enter a snapshot base filename first.".to_string();
            return;
        }
        self.persistent_pin_status = match training::save_versioned_checkpoint(
            &PathBuf::from(base_path),
            model,
        ) {
            Ok(path) => format!(
                "Saved persistent rollback snapshot to {}. Earlier versions were kept; active model unchanged.",
                path.display()
            ),
            Err(error) => error,
        };
    }

    fn restore_latest_persistent_model_snapshot(&mut self) {
        if self.corpus_training_running {
            self.persistent_pin_status =
                "Wait for training to finish before restoring a persistent snapshot.".to_string();
            return;
        }
        let base_path = self.persistent_pin_path.trim();
        if base_path.is_empty() {
            self.persistent_pin_status = "Enter the snapshot base filename first.".to_string();
            return;
        }
        match training::load_latest_versioned_checkpoint(&PathBuf::from(base_path)) {
            Ok((path, model)) => {
                let context_unit = if model.tokenizer.is_some() {
                    "tokens"
                } else {
                    "chars"
                };
                self.trained_model = Some(model.clone());
                self.corpus_training_report = None;
                self.corpus_training_progress = None;
                self.prediction_output.clear();
                self.corpus_training_status =
                    "Restored a persistent snapshot as the active in-memory harness model. Snapshot files and the session pin were not changed.".to_string();
                self.persistent_pin_status = format!(
                    "Restored latest snapshot from {} · seed {:016x} · {} symbols · context {} {context_unit} / {} buckets.",
                    path.display(),
                    model.seed,
                    model.vocabulary.len(),
                    model.context_length,
                    model.context_buckets
                );
            }
            Err(error) => self.persistent_pin_status = error,
        }
    }

    fn lock_current_skill_snapshot(&mut self) {
        if self.corpus_training_running {
            self.skill_library_status =
                "Wait for training to finish before locking a snapshot.".into();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.skill_library_status = "Train or load a model before locking a snapshot.".into();
            return;
        };
        let library_dir = match skill_library::default_skill_library_dir() {
            Ok(path) => path,
            Err(error) => {
                self.skill_library_status = error;
                return;
            }
        };
        match skill_library::lock_model_snapshot(&library_dir, &self.skill_name, &model) {
            Ok(path) => {
                self.skill_library_status = format!(
                    "Locked an immutable model-only snapshot at {}. The active model was unchanged.",
                    path.display()
                );
                self.refresh_skill_library();
            }
            Err(error) => self.skill_library_status = error,
        }
    }

    fn load_latest_skill_snapshot(&mut self) {
        if self.corpus_training_running {
            self.skill_library_status =
                "Wait for training to finish before loading a snapshot.".into();
            return;
        }
        let library_dir = match skill_library::default_skill_library_dir() {
            Ok(path) => path,
            Err(error) => {
                self.skill_library_status = error;
                return;
            }
        };
        match skill_library::load_latest_model_snapshot(&library_dir, &self.skill_name) {
            Ok((path, model)) => {
                let context_unit = if model.tokenizer.is_some() {
                    "tokens"
                } else {
                    "chars"
                };
                self.trained_model = Some(model.clone());
                self.corpus_training_report = None;
                self.corpus_training_progress = None;
                self.prediction_output.clear();
                self.corpus_training_status =
                    "Loaded a local model-only snapshot; no QA validation or Auto-Learn is implied."
                        .into();
                self.skill_library_status = format!(
                    "Loaded latest snapshot from {} · seed {:016x} · {} symbols · context {} {context_unit}.",
                    path.display(),
                    model.seed,
                    model.vocabulary.len(),
                    model.context_length
                );
            }
            Err(error) => self.skill_library_status = error,
        }
    }

    fn refresh_skill_library(&mut self) {
        match skill_library::default_skill_library_dir() {
            Ok(directory) => match skill_library::list_skill_names(&directory) {
                Ok(names) if names.is_empty() => {
                    self.skill_library_names =
                        format!("{} · no saved model snapshots yet.", directory.display());
                }
                Ok(names) => {
                    self.skill_library_names = format!(
                        "{} · saved model snapshots: {}",
                        directory.display(),
                        names.join(", ")
                    );
                }
                Err(error) => self.skill_library_names = error,
            },
            Err(error) => self.skill_library_names = error,
        }
    }

    fn pin_current_model(&mut self) {
        if self.corpus_training_running {
            self.model_pin_status =
                "Wait for training to finish before pinning a model.".to_string();
            return;
        }
        let Some(model) = self.trained_model.clone() else {
            self.model_pin_status = "Train or load a model before pinning it.".to_string();
            return;
        };
        let context_unit = if model.tokenizer.is_some() {
            "tokens"
        } else {
            "chars"
        };
        self.pinned_model = Some(model.clone());
        self.model_pin_status = format!(
            "Pinned this session's model · seed {:016x} · {} symbols · context {} {context_unit} / {} buckets. Pinning again replaces this snapshot.",
            model.seed,
            model.vocabulary.len(),
            model.context_length,
            model.context_buckets
        );
    }

    fn rollback_to_pinned_model(&mut self) {
        if self.corpus_training_running {
            self.model_pin_status =
                "Wait for training to finish before restoring the pinned model.".to_string();
            return;
        }
        let Some(model) = self.pinned_model.clone() else {
            self.model_pin_status =
                "No pinned model is available in this Studio session.".to_string();
            return;
        };
        let context_unit = if model.tokenizer.is_some() {
            "tokens"
        } else {
            "chars"
        };
        self.trained_model = Some(model.clone());
        self.corpus_training_report = None;
        self.corpus_training_progress = None;
        self.prediction_output.clear();
        self.corpus_training_status =
            "Restored the pinned model as the current harness model. Checkpoint files were not changed.".to_string();
        self.model_pin_status = format!(
            "Rolled back to the pinned model · seed {:016x} · {} symbols · context {} {context_unit} / {} buckets. The pin remains available for another rollback.",
            model.seed,
            model.vocabulary.len(),
            model.context_length,
            model.context_buckets
        );
    }

    fn clear_model_pin(&mut self) {
        if self.corpus_training_running {
            self.model_pin_status =
                "Wait for training to finish before clearing the model pin.".to_string();
            return;
        }
        self.pinned_model = None;
        self.model_pin_status = "Cleared the session-only model pin.".to_string();
    }

    fn spawn_layer_streaming(&mut self) {
        self.streaming_running = true;
        self.core_status = "Writing packed ternary layers to a temporary file, then reading with a bounded prefetch buffer…".to_string();
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-layer-streaming-demo".to_string())
            .spawn(move || {
                let result = streaming::run_layer_streaming_demo();
                let _ = sender.send(AppEvent::LayerStreaming(result));
            })
        {
            self.streaming_running = false;
            self.core_status = format!("Could not start layer streaming: {error}");
        }
    }

    fn spawn_hyperdimensional_demo(&mut self) {
        self.hyperdimensional_running = true;
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-hypervector-demo".to_string())
            .spawn(move || {
                let report = alternatives::run_hyperdimensional_demo();
                let _ = sender.send(AppEvent::Hyperdimensional(report));
            })
        {
            self.hyperdimensional_running = false;
            self.core_status = format!("Could not start hypervector demo: {error}");
        }
    }

    fn spawn_lookup_demo(&mut self) {
        self.lookup_running = true;
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-lut-demo".to_string())
            .spawn(move || {
                let report = alternatives::run_lookup_table_demo();
                let _ = sender.send(AppEvent::Lookup(report));
            })
        {
            self.lookup_running = false;
            self.core_status = format!("Could not start lookup-table demo: {error}");
        }
    }

    fn spawn_spiking_demo(&mut self) {
        self.spiking_running = true;
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-spiking-demo".to_string())
            .spawn(move || {
                let report = alternatives::run_spiking_demo();
                let _ = sender.send(AppEvent::Spiking(report));
            })
        {
            self.spiking_running = false;
            self.core_status = format!("Could not start spiking-network demo: {error}");
        }
    }

    fn spawn_micro_moe_demo(&mut self) {
        self.micro_moe_running = true;
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-micro-moe-demo".to_string())
            .spawn(move || {
                let result = micro_moe::run_micro_moe_demo();
                let _ = sender.send(AppEvent::MicroMoe(result));
            })
        {
            self.micro_moe_running = false;
            self.core_status = format!("Could not start disk-expert demo: {error}");
        }
    }

    fn spawn_reservoir_demo(&mut self) {
        self.reservoir_running = true;
        let sender = self.event_sender.clone();
        if let Err(error) = thread::Builder::new()
            .name("seedcore-rule110-reservoir-demo".to_string())
            .spawn(move || {
                let report = reservoir::run_rule110_reservoir_demo();
                let _ = sender.send(AppEvent::Reservoir(report));
            })
        {
            self.reservoir_running = false;
            self.core_status = format!("Could not start reservoir demo: {error}");
        }
    }

    fn poll_events(&mut self, context: &egui::Context) {
        loop {
            match self.event_receiver.try_recv() {
                Ok(AppEvent::Context(result)) => match result {
                    Ok((snapshot, contents)) => {
                        self.project_files = snapshot.files.len();
                        self.index_status = format!(
                            "Indexed {} text files across {} directories{}; wrote .localloop/project_state.md ({} bytes).",
                            snapshot.files.len(),
                            snapshot.directories_scanned,
                            if snapshot.truncated { "; one or more scan limits were reached" } else { "" },
                            contents.len()
                        );
                        self.project_context_preview = contents;
                    }
                    Err(error) => self.index_status = error,
                },
                Ok(AppEvent::Generated {
                    mode,
                    result,
                    conditioned_media,
                    source,
                    verification_status,
                    training_pending,
                }) => {
                    self.generation_running = training_pending;
                    let contribution_outcome = match result.as_ref() {
                        Ok(output) if output.trim().is_empty() => {
                            community_contributions::GenerationOutcome::Empty
                        }
                        Ok(_) => community_contributions::GenerationOutcome::Nonempty,
                        Err(_) => community_contributions::GenerationOutcome::Error,
                    };
                    if self
                        .community_contributions
                        .record_outcome(&source, contribution_outcome)
                    {
                        if let Err(error) = self.community_contributions.save_default() {
                            self.community_contributions_status = format!(
                                "Aggregate counters are in memory but could not be saved: {error}"
                            );
                        }
                    }
                    match result {
                        Ok(output) if output.trim().is_empty() => {
                            self.assistant_output.clear();
                            self.assistant_status = "The procedural model returned no text. Try a different prompt or train a different checkpoint.".to_string();
                        }
                        Ok(output) => {
                            self.assistant_output = output;
                            self.assistant_status = match mode {
                                AssistantMode::CodingDiff => format!("{source} draft received. It has not been applied or tested."),
                                AssistantMode::GeneralQuestion => format!("{source} response received. It has not been externally verified."),
                            };
                            if training_pending {
                                self.assistant_status
                                    .push_str(" Chimera is now learning from this answered turn.");
                            }
                            if let Some(media) = conditioned_media {
                                let description = match media {
                                    ConditioningMedia::Image => "Image patches",
                                    ConditioningMedia::Audio => "Decoded audio chunks",
                                    ConditioningMedia::Video => {
                                        "Sampled video frames and any embedded audio"
                                    }
                                };
                                self.assistant_status.push_str(&format!(
                                    " {description} conditioned the same procedural model through its fixed seed-derived projector. Paired supervision is available in Training Studio, but this output does not demonstrate semantic media understanding."
                                ));
                            }
                            #[cfg(not(target_os = "android"))]
                            if source == "GGUF" && verification_status.is_some() {
                                self.gguf_last_verified_path = self
                                    .gguf_runtime
                                    .as_ref()
                                    .map(|runtime| runtime.model_path().to_path_buf());
                            }
                            if let Some(verification_status) = verification_status {
                                self.assistant_status.push_str(" ");
                                self.assistant_status.push_str(&verification_status);
                            }
                            self.checked_patch = None;
                            self.sandbox_report = None;
                            self.sandbox_status =
                                "Draft received; no sandbox check has been run on it yet."
                                    .to_string();
                        }
                        Err(error) => self.assistant_status = error,
                    }
                    self.save_active_chat_reply();
                }
                Ok(AppEvent::PostAnswerTraining(status)) => {
                    self.generation_running = false;
                    self.assistant_status.push_str(" ");
                    self.assistant_status.push_str(&status);
                }
                #[cfg(not(target_os = "android"))]
                Ok(AppEvent::GgufScan(result)) => match result {
                    Ok(files) => {
                        self.gguf_status = format!(
                            "Found {} valid GGUF file(s). Files stay at their current paths.",
                            files.len()
                        );
                        self.gguf_local_models = files;
                    }
                    Err(error) => self.gguf_status = format!("GGUF scan failed: {error}"),
                },
                #[cfg(not(target_os = "android"))]
                Ok(AppEvent::GgufLoaded(result)) => match result {
                    Ok(runtime) => {
                        self.gguf_model_path = runtime.model_path().to_string_lossy().into_owned();
                        self.gguf_status = format!(
                            "llama.cpp loaded exact file {} ({}; source: {}; quantization: {}) using {} · {}. Load verified; generation and exact Chimera mapping/fusion are reported after a successful request.",
                            runtime.model_name(),
                            runtime.architecture(),
                            runtime.source(),
                            runtime.quantization().unwrap_or("unknown"),
                            runtime.backend_name(),
                            runtime.device_status()
                        );
                        self.gguf_runtime = Some(runtime);
                    }
                    Err(error) => self.gguf_status = format!("GGUF load failed: {error}"),
                },
                Ok(AppEvent::PatchChecked {
                    root,
                    patch,
                    result,
                }) => {
                    self.patch_check_running = false;
                    match result {
                        Ok(status) => {
                            self.checked_patch = Some((root, patch));
                            self.assistant_status = status;
                        }
                        Err(error) => {
                            self.checked_patch = None;
                            self.assistant_status = format!("Patch check failed: {error}");
                        }
                    }
                }
                Ok(AppEvent::PatchApplied(result)) => {
                    self.patch_apply_running = false;
                    match result {
                        Ok(status) => {
                            self.operation_status = status;
                            self.checked_patch = None;
                        }
                        Err(error) => {
                            self.operation_status = format!("Patch apply failed: {error}")
                        }
                    }
                }
                Ok(AppEvent::SandboxChecked(result)) => {
                    self.sandbox_check_running = false;
                    match result {
                        Ok(report) => {
                            self.sandbox_status = report.summary();
                            self.sandbox_report = Some(report.clone());
                            self.queue_auto_learn_evidence(&report);
                        }
                        Err(error) => {
                            self.sandbox_status = format!("Sandbox check could not run: {error}");
                            self.sandbox_report = None;
                            self.auto_learn_pending = None;
                            self.auto_learn_status = "No evidence was produced because the isolated check could not run.".into();
                        }
                    }
                }
                Ok(AppEvent::BrowserChecked(result)) => {
                    self.sandbox_check_running = false;
                    match result {
                        Ok(browser_report) => {
                            let report = browser_report.report();
                            self.sandbox_status = report.summary();
                            self.sandbox_report = Some(report.clone());
                            self.queue_browser_auto_learn_evidence(&browser_report);
                        }
                        Err(error) => {
                            self.sandbox_status = format!("Browser QA could not run: {error}");
                            self.sandbox_report = None;
                            self.auto_learn_pending = None;
                            self.auto_learn_status = "No browser evidence was produced because the isolated browser check could not run.".into();
                        }
                    }
                }
                Ok(AppEvent::AutoLearnCompleted {
                    interaction_token,
                    baseline_model,
                    result,
                }) => {
                    self.auto_learn_running = false;
                    if !self.auto_learn_enabled
                        || self.last_user_interaction != interaction_token
                        || self.trained_model.as_ref() != Some(&baseline_model)
                    {
                        self.auto_learn_status = "Candidate discarded: user activity resumed, Auto-Learn was disabled, or the active model changed during evaluation.".into();
                        continue;
                    }
                    match result {
                        Ok(run) => {
                            self.auto_learn_quality = Some(run.quality.clone());
                            if run.quality.accepted {
                                self.auto_learn_rollback =
                                    Some((baseline_model.clone(), run.candidate_model.clone()));
                                self.trained_model = Some(run.candidate_model);
                                self.corpus_training_report = None;
                                self.corpus_training_progress = None;
                                self.prediction_output.clear();
                                self.auto_learn_status = format!(
                                    "Adopted seed {:016x} after the held-out no-regression guard passed on {} examples. Previous model is available for one-step session rollback; no project, checkpoint, or Skill Library file was written.",
                                    run.quality.candidate_seed, run.quality.examples
                                );
                            } else {
                                self.auto_learn_status = format!(
                                    "Candidate not adopted: {} ({} examples; loss {:.4} → {:.4}, accuracy {:.2}% → {:.2}%).",
                                    run.quality.reason,
                                    run.quality.examples,
                                    run.quality.baseline_loss,
                                    run.quality.candidate_loss,
                                    run.quality.baseline_accuracy_percent,
                                    run.quality.candidate_accuracy_percent
                                );
                            }
                        }
                        Err(error) => {
                            self.auto_learn_quality = None;
                            self.auto_learn_status =
                                format!("Candidate rejected; no model change was made: {error}");
                        }
                    }
                }
                Ok(AppEvent::ProceduralBenchmark(result)) => {
                    self.benchmark_running = false;
                    match result {
                        Ok(report) => {
                            self.core_status = "Benchmark complete. Output matched the materialized reference; timings are measurements on this host only.".to_string();
                            self.benchmark_report = Some(report);
                        }
                        Err(error) => {
                            self.core_status = format!("Procedural benchmark failed: {error}")
                        }
                    }
                }
                Ok(AppEvent::SeedTraining(report)) => {
                    self.seed_search_running = false;
                    self.core_status = "Seed search complete on a tiny synthetic XOR task; this is not evidence of language-model capability.".to_string();
                    self.seed_report = Some(report);
                }
                Ok(AppEvent::LayerStreaming(result)) => {
                    self.streaming_running = false;
                    match result {
                        Ok(report) => {
                            self.core_status = "Layer stream completed. Timings are from the current host and may mostly reflect OS cache.".to_string();
                            self.streaming_report = Some(report);
                        }
                        Err(error) => self.core_status = format!("Layer streaming failed: {error}"),
                    }
                }
                Ok(AppEvent::Hyperdimensional(report)) => {
                    self.hyperdimensional_running = false;
                    self.hyperdimensional_report = Some(report);
                }
                Ok(AppEvent::Lookup(report)) => {
                    self.lookup_running = false;
                    self.lookup_report = Some(report);
                }
                Ok(AppEvent::Spiking(report)) => {
                    self.spiking_running = false;
                    self.spiking_report = Some(report);
                }
                Ok(AppEvent::CorpusIndexBuilt(result)) => {
                    self.context_corpus_index_running = false;
                    match result {
                        Ok(report) => {
                            self.context_corpus_index_status = format!(
                                "Indexed {} source file(s), {} tokens, {} exact n-gram records, and {} corpus-derived semantic terms ({}-byte n-gram index, {}-byte semantic index){}.",
                                report.source_count,
                                report.token_count,
                                report.record_count,
                                report.semantic_vocabulary_size,
                                report.index_bytes,
                                report.semantic_bytes,
                                if report.truncated { " · a safety bound truncated the selected corpus" } else { "" }
                            );
                            self.context_corpus_build_report = Some(report);
                        }
                        Err(error) => {
                            self.context_corpus_index_status =
                                format!("Corpus index build failed: {error}");
                            self.context_corpus_build_report = None;
                        }
                    }
                }
                Ok(AppEvent::CorpusLookup(result)) => {
                    self.context_corpus_search_running = false;
                    match result {
                        Ok(report) => {
                            self.context_corpus_index_status = format!(
                                "Checked {} exact phrase(s) and {} semantic alternative(s); found {} exact and {} corpus-derived semantic match(es) in a {}-byte n-gram index.",
                                report.distinct_ngrams_checked,
                                report.semantic_expansions_checked,
                                report.exact_hit_count,
                                report.semantic_hit_count,
                                report.index_bytes
                            );
                            self.context_corpus_search_report = Some(report);
                        }
                        Err(error) => {
                            self.context_corpus_index_status =
                                format!("Corpus lookup failed: {error}");
                            self.context_corpus_search_report = None;
                        }
                    }
                }
                Ok(AppEvent::MicroMoe(result)) => {
                    self.micro_moe_running = false;
                    match result {
                        Ok(report) => {
                            self.core_status = "Packed expert demo complete; this is CPU file I/O, not a trained MoE or direct-storage benchmark.".to_string();
                            self.micro_moe_report = Some(report);
                        }
                        Err(error) => {
                            self.core_status = format!("Packed expert demo failed: {error}")
                        }
                    }
                }
                Ok(AppEvent::Reservoir(report)) => {
                    self.reservoir_running = false;
                    self.core_status = "Rule 110 reservoir demo complete on a tiny synthetic task; it does not demonstrate language ability.".to_string();
                    self.reservoir_report = Some(report);
                }
                Ok(AppEvent::CorpusTrainingProgress(progress)) => {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    self.corpus_training_status = if cancellation_requested
                        && progress.epoch < progress.epochs
                    {
                        format!(
                            "Cancellation requested · epoch {}/{} complete; stopping at the next boundary · train loss {:.3} · held-out loss {:.3} · held-out next-character accuracy {:.1}% · {:.1} train examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    } else if cancellation_requested {
                        format!(
                            "Final epoch {}/{} is already complete · train loss {:.3} · held-out loss {:.3} · held-out next-character accuracy {:.1}% · {:.1} train examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    } else {
                        format!(
                            "Epoch {}/{} · train loss {:.3} · held-out loss {:.3} · held-out next-character accuracy {:.1}% · {:.1} train examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    };
                    self.corpus_training_progress = Some(progress);
                }
                Ok(AppEvent::CorpusTraining(result)) => {
                    self.corpus_training_running = false;
                    self.corpus_training_cancel = None;
                    match *result {
                        Ok(report) if report.cancelled && report.epochs_completed == 0 => {
                            let action = if report.continued_from_existing_model {
                                "Continuation"
                            } else {
                                "New training"
                            };
                            self.corpus_training_status = format!(
                                "{action} cancelled before the first complete epoch; the current in-memory model was left unchanged."
                            );
                            self.corpus_training_progress = None;
                            self.corpus_training_report = None;
                        }
                        Ok(report) => {
                            let action =
                                match (report.cancelled, report.continued_from_existing_model) {
                                    (true, true) => "Continuation cancelled",
                                    (true, false) => "Training cancelled",
                                    (false, true) => "Continuation finished",
                                    (false, false) => "Training finished",
                                };
                            self.corpus_training_status = format!(
                                "{action} after {} completed epoch(s) · {} train / {} held-out examples · {}-character context. This is still a tiny character model, not coding or general Q&A ability.",
                                report.epochs_completed, report.training_examples, report.validation_examples, report.model.context_length
                            );
                            self.trained_model = Some(report.model.clone());
                            self.corpus_training_report = Some(report);
                        }
                        Err(error) => {
                            self.corpus_training_status =
                                format!("Corpus training failed: {error}");
                        }
                    }
                }
                Ok(AppEvent::TokenCorpusTrainingProgress(progress)) => {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    self.token_training_status = if cancellation_requested
                        && progress.epoch < progress.epochs
                    {
                        format!(
                            "Cancellation requested · epoch {}/{} complete · train loss {:.3} · held-out loss {:.3} · held-out next-token accuracy {:.1}% · {:.1} next-token examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    } else if cancellation_requested {
                        format!(
                            "Final epoch {}/{} is already complete · train loss {:.3} · held-out loss {:.3} · held-out next-token accuracy {:.1}% · {:.1} next-token examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    } else {
                        format!(
                            "Epoch {}/{} · train loss {:.3} · held-out loss {:.3} · held-out next-token accuracy {:.1}% · {:.1} next-token examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    };
                    self.token_training_progress = Some(progress);
                }
                Ok(AppEvent::TokenCorpusTraining(result)) => {
                    self.corpus_training_running = false;
                    self.corpus_training_cancel = None;
                    self.corpus_training_is_tokenized = true;
                    self.corpus_training_is_supervised = false;
                    self.corpus_training_status =
                        "BPE training status and metrics are shown in the token-training panel."
                            .into();
                    match *result {
                        Ok(report) if report.cancelled && report.epochs_completed == 0 => {
                            let action = if report.continued_from_existing_model {
                                "Token continuation"
                            } else {
                                "BPE training"
                            };
                            self.token_training_status = format!(
                                "{action} cancelled before the first complete epoch; the active model was left unchanged."
                            );
                            self.token_training_progress = None;
                            self.token_training_report = None;
                        }
                        Ok(report) => {
                            let action =
                                match (report.cancelled, report.continued_from_existing_model) {
                                    (true, true) => "Token continuation cancelled",
                                    (true, false) => "BPE training cancelled",
                                    (false, true) => "Token continuation finished",
                                    (false, false) => "BPE training finished",
                                };
                            self.token_training_status = format!(
                                "{action} after {} completed epoch(s) · {} train / {} validation / {} test tokens · {}-token context. Test metrics are held out from training but do not establish coding or conversational ability.",
                                report.epochs_completed,
                                report.training_tokens,
                                report.validation_tokens,
                                report.test_tokens,
                                report.model.context_length
                            );
                            self.trained_model = Some(report.model.clone());
                            self.token_training_report = Some(report);
                        }
                        Err(error) => {
                            let status = format!("Token corpus training failed: {error}");
                            self.token_training_status = status.clone();
                            self.corpus_training_status = status;
                        }
                    }
                }
                Ok(AppEvent::TokenProjectionBenchmark(result)) => {
                    self.token_projection_benchmark_running = false;
                    match result {
                        Ok(Some(report)) => {
                            self.token_projection_benchmark_status =
                                "Benchmark complete for the captured model snapshot; timings are local CPU measurements, not target-device or held-out throughput.".into();
                            self.token_projection_benchmark_report = Some(report);
                        }
                        Ok(None) => {
                            self.token_projection_benchmark_status =
                                "No seed-regenerated tanh-RNN projections were available to benchmark.".into();
                            self.token_projection_benchmark_report = None;
                        }
                        Err(error) => {
                            self.token_projection_benchmark_status =
                                format!("BPE projection benchmark failed: {error}");
                            self.token_projection_benchmark_report = None;
                        }
                    }
                }
                Ok(AppEvent::TokenProjectionCacheBudgetBenchmark(result)) => {
                    self.token_projection_cache_budget_benchmark_running = false;
                    match result {
                        Ok(Some(report)) => {
                            self.token_projection_cache_budget_benchmark_status =
                                "Benchmark complete for the captured model snapshot; throughput is a local CPU diagnostic, not peak-memory or target-device evidence.".into();
                            self.token_projection_cache_budget_benchmark_report = Some(report);
                        }
                        Ok(None) => {
                            self.token_projection_cache_budget_benchmark_status =
                                "Not applicable: requires compact, adapter-free all-tanh-RNN projections without TTT.".into();
                            self.token_projection_cache_budget_benchmark_report = None;
                        }
                        Err(error) => {
                            self.token_projection_cache_budget_benchmark_status =
                                format!("Projection-cache budget benchmark failed: {error}");
                            self.token_projection_cache_budget_benchmark_report = None;
                        }
                    }
                }
                Ok(AppEvent::TokenProjectionCacheBudgetSweepBenchmark(result)) => {
                    self.token_projection_cache_budget_benchmark_running = false;
                    self.token_projection_cache_budget_benchmark_report = None;
                    match result {
                        Ok(Some(report)) => {
                            self.token_projection_cache_budget_benchmark_status =
                                "Five-point sweep complete for the captured model snapshot using one shared full-cache reference; timings are local CPU diagnostics, not peak-memory or target-device evidence.".into();
                            self.token_projection_cache_budget_sweep_report = Some(report);
                        }
                        Ok(None) => {
                            self.token_projection_cache_budget_benchmark_status =
                                "Not applicable: requires compact, adapter-free all-tanh-RNN projections without TTT.".into();
                            self.token_projection_cache_budget_sweep_report = None;
                        }
                        Err(error) => {
                            self.token_projection_cache_budget_benchmark_status =
                                format!("Projection-cache budget sweep failed: {error}");
                            self.token_projection_cache_budget_sweep_report = None;
                        }
                    }
                }
                Ok(AppEvent::IncrementalGenerationBenchmark(result)) => {
                    self.incremental_generation_benchmark_running = false;
                    match result {
                        Ok(Some(report)) => {
                            self.incremental_generation_benchmark_status =
                                "Benchmark complete for the captured model snapshot; fixed-prefix timings are local CPU diagnostics, not generation-quality or target-device evidence.".into();
                            self.incremental_generation_benchmark_report = Some(report);
                        }
                        Ok(None) => {
                            self.incremental_generation_benchmark_status =
                                "Not applicable: requires context length > 1 and an adapter-free all-tanh-RNN stack without TTT.".into();
                            self.incremental_generation_benchmark_report = None;
                        }
                        Err(error) => {
                            self.incremental_generation_benchmark_status =
                                format!("Incremental-generation benchmark failed: {error}");
                            self.incremental_generation_benchmark_report = None;
                        }
                    }
                }
                Ok(AppEvent::SupervisedTokenTrainingProgress(progress)) => {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    self.supervised_training_status = if cancellation_requested
                        && progress.epoch < progress.epochs
                    {
                        format!(
                            "Cancellation requested · epoch {}/{} complete · train response loss {:.3} · held-out response loss {:.3} · held-out next-response-token accuracy {:.1}% · {:.1} response-target examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    } else if cancellation_requested {
                        format!(
                            "Final epoch {}/{} is already complete · train response loss {:.3} · held-out response loss {:.3} · held-out next-response-token accuracy {:.1}% · {:.1} response-target examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    } else {
                        format!(
                            "Epoch {}/{} · train response loss {:.3} · held-out response loss {:.3} · held-out next-response-token accuracy {:.1}% · {:.1} response-target examples/s",
                            progress.epoch,
                            progress.epochs,
                            progress.train_loss,
                            progress.validation_loss,
                            progress.validation_accuracy_percent,
                            progress.training_examples_per_second
                        )
                    };
                    self.supervised_training_progress = Some(progress);
                }
                Ok(AppEvent::SupervisedTokenTraining(result)) => {
                    self.corpus_training_running = false;
                    self.corpus_training_is_tokenized = true;
                    self.corpus_training_is_supervised = true;
                    self.corpus_training_cancel = None;
                    self.token_training_status =
                        "Supervised response-only results are shown in the JSONL training panel."
                            .into();
                    self.corpus_training_status =
                        "Supervised response-only metrics are shown in the JSONL training panel."
                            .into();
                    match *result {
                        Ok(report) if report.cancelled && report.epochs_completed == 0 => {
                            self.supervised_training_status =
                                "Supervised run cancelled before the first complete epoch; the active model was left unchanged.".into();
                            self.supervised_training_progress = None;
                            self.supervised_training_report = None;
                        }
                        Ok(report) => {
                            let action = if report.cancelled {
                                "Supervised run cancelled"
                            } else if report.continued_from_existing_model {
                                "Supervised continuation finished"
                            } else {
                                "Supervised training finished"
                            };
                            self.supervised_training_status = format!(
                                "{action} after {} epoch(s) · {} train / {} validation / {} test conversations; metrics use assistant-response targets only (bounded samples for large splits). This is not a held-out coding/chat capability result.",
                                report.epochs_completed,
                                report.training_conversations,
                                report.validation_conversations,
                                report.test_conversations
                            );
                            self.trained_model = Some(report.model.clone());
                            self.supervised_training_report = Some(report);
                        }
                        Err(error) => {
                            let status = format!("Supervised token training failed: {error}");
                            self.supervised_training_status = status.clone();
                            self.corpus_training_status = status;
                        }
                    }
                }
                Ok(AppEvent::SupervisedTokenGenerationEvaluation(result)) => {
                    self.supervised_generation_evaluation_running = false;
                    match *result {
                        Ok(report) => {
                            self.supervised_generation_evaluation_status = format!(
                                "Generated {} of {} chronological test-tail assistant turns from {} with captured model seed {:016x}. Scores are text-overlap diagnostics, not a capability grade.",
                                report.evaluated_assistant_turns,
                                report.available_test_assistant_turns,
                                report.source_label,
                                report.model_seed
                            );
                            self.supervised_generation_evaluation_report = Some(report);
                        }
                        Err(error) => {
                            self.supervised_generation_evaluation_status =
                                format!("Held-out response generation failed: {error}");
                            self.supervised_generation_evaluation_report = None;
                        }
                    }
                }
                #[cfg(not(target_os = "android"))]
                Ok(AppEvent::PairedMediaDraftEntryValidated(result)) => {
                    self.paired_media_entry_validation_running = false;
                    match result {
                        Ok(entry) => match self.append_paired_media_entry(entry) {
                            Ok(()) => {
                                self.paired_media_prompt.clear();
                                self.paired_media_target.clear();
                            }
                            Err(error) => self.paired_media_dataset_status = error,
                        },
                        Err(error) => {
                            self.paired_media_dataset_status =
                                format!("Selected pair was not added: {error}");
                        }
                    }
                }
                #[cfg(not(target_os = "android"))]
                Ok(AppEvent::PairedMediaPartValidated { pair_index, result }) => {
                    self.paired_media_entry_validation_running = false;
                    match result {
                        Ok(path) => {
                            if let Err(error) = self.append_paired_media_part(pair_index, path) {
                                self.paired_media_dataset_status = error;
                            }
                        }
                        Err(error) => {
                            self.paired_media_dataset_status =
                                format!("Media part was not added: {error}");
                        }
                    }
                }
                Ok(AppEvent::PairedMediaProgress(progress)) => {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    self.paired_media_training_status = format!(
                        "{}epoch {}/{} · paired next-character loss {:.3} · {} media-conditioned character updates · {:.2}s",
                        if cancellation_requested {
                            "Cancellation requested · "
                        } else {
                            ""
                        },
                        progress.epoch,
                        progress.epochs,
                        progress.loss,
                        progress.target_updates,
                        progress.elapsed_seconds
                    );
                }
                Ok(AppEvent::PairedMediaTraining(result)) => {
                    self.corpus_training_running = false;
                    self.corpus_training_cancel = None;
                    match *result {
                        Ok(report) if report.cancelled && report.epochs_completed == 0 => {
                            self.paired_media_training_status =
                                "Paired-media training cancelled before a complete epoch; the active model was left unchanged.".into();
                            self.paired_media_training_report = Some(report);
                        }
                        Ok(report) => {
                            let state = if report.cancelled {
                                "stopped after a complete epoch"
                            } else {
                                "finished"
                            };
                            self.paired_media_training_status = format!(
                                "Paired-media training {state} · {} epoch(s) · {} media/text pairs · {} target characters · loss {:.3} → {:.3}. The matching modality projector and recurrent/readout weights were updated; this does not establish semantic media understanding.",
                                report.epochs_completed,
                                report.pairs,
                                report.target_characters,
                                report.initial_loss,
                                report.final_loss
                            );
                            self.trained_model = Some(report.model.clone());
                            self.corpus_training_report = None;
                            self.corpus_training_progress = None;
                            self.paired_media_training_report = Some(report);
                        }
                        Err(error) => {
                            self.paired_media_training_status =
                                format!("Paired-media training failed: {error}");
                            self.paired_media_training_report = None;
                        }
                    }
                }
                Ok(AppEvent::TwoPhaseProgress(update)) => {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    match update {
                        training::TwoPhaseProgress::Warmup(progress) => {
                            self.corpus_training_status = format!(
                                "{}warmup epoch {}/{} · train loss {:.3} · selection-validation loss {:.3} · {:.1}% next-character accuracy · {:.1} train examples/s",
                                if cancellation_requested { "Cancellation requested · " } else { "" },
                                progress.epoch,
                                progress.epochs,
                                progress.train_loss,
                                progress.validation_loss,
                                progress.validation_accuracy_percent,
                                progress.training_examples_per_second
                            );
                            self.corpus_training_progress = Some(progress);
                        }
                        training::TwoPhaseProgress::DenseProjectionControl(progress) => {
                            self.corpus_training_status = format!(
                                "{}dense projection control epoch {}/{} · train loss {:.3} · selection-validation loss {:.3} · {:.1}% next-character accuracy · {:.1} train examples/s",
                                if cancellation_requested { "Cancellation requested · " } else { "" },
                                progress.epoch,
                                progress.epochs,
                                progress.train_loss,
                                progress.validation_loss,
                                progress.validation_accuracy_percent,
                                progress.training_examples_per_second
                            );
                            self.corpus_training_progress = Some(progress);
                        }
                        training::TwoPhaseProgress::Evolution(status) => {
                            self.corpus_training_progress = None;
                            self.corpus_training_status = if cancellation_requested {
                                format!("Cancellation requested · {status}")
                            } else {
                                status
                            };
                        }
                    }
                }
                Ok(AppEvent::TwoPhaseTraining(result)) => {
                    self.corpus_training_running = false;
                    self.corpus_training_cancel = None;
                    match *result {
                        Ok(report)
                            if report.warmup.cancelled && report.warmup.epochs_completed == 0 =>
                        {
                            self.corpus_training_status =
                                "Two-phase run cancelled before a complete warmup epoch; the active model was left unchanged.".to_string();
                            self.corpus_training_progress = None;
                            self.corpus_training_report = None;
                            self.two_phase_report = Some(report);
                        }
                        Ok(report) => {
                            let warmup = &report.warmup;
                            let warmup_state = if warmup.cancelled {
                                "warmup cancelled"
                            } else {
                                "warmup complete"
                            };
                            let evolution_state = match (&report.evolution, &report.evolution_error) {
                                (Some(evolution), _) => format!(
                                    "{} of {} seed candidate fits completed{}; the best candidate remains uninstalled until explicitly adopted",
                                    evolution.total_candidate_fits,
                                    evolution.candidates_requested,
                                    if evolution.cancelled { " before cancellation" } else { "" }
                                ),
                                (None, Some(error)) => format!("optional evolution failed: {error}"),
                                (None, None) => "optional seed evolution was disabled or skipped".to_string(),
                            };
                            let projection_control_state =
                                match &report.dense_tanh_rnn_projection_control {
                                    Some(control) => format!(
                                        " · same-seed dense control {} after {} epoch(s): compact/dense final-test loss {:.3}/{:.3} (Δ {:+.3}), accuracy {:.1}%/{:.1}%, raw payload {}/{} B",
                                        if control.cancelled { "cancelled" } else { "complete" },
                                        control.epochs_completed,
                                        report.warmup_test.loss,
                                        control.test.loss,
                                        control.test.loss - report.warmup_test.loss,
                                        report.warmup_test.accuracy_percent,
                                        control.test.accuracy_percent,
                                        report.warmup.model.seed_weight_storage_profile().raw_stored_model_payload_bytes(),
                                        control.storage.raw_stored_model_payload_bytes()
                                    ),
                                    None if report.tanh_rnn_projection_benchmark.is_some() =>
                                        " · dense control skipped because compact warmup was cancelled".to_string(),
                                    None => String::new(),
                                };
                            self.corpus_training_status = format!(
                                "Two-phase run · {warmup_state} after {} epoch(s) · {} train / {} selection-validation examples · {:.1} measured train examples/s · final-test loss {:.3} / accuracy {:.1}% on {} examples{projection_control_state} · {evolution_state}. CPU-only: VRAM unavailable; examples/s is a character-target proxy, not tokens/s.",
                                warmup.epochs_completed,
                                warmup.training_examples,
                                warmup.validation_examples,
                                warmup.history.last().map_or(0.0, |point| point.training_examples_per_second),
                                report.warmup_test.loss,
                                report.warmup_test.accuracy_percent,
                                report.independent_test_examples
                            );
                            self.trained_model = Some(warmup.model.clone());
                            self.corpus_training_report = Some(warmup.clone());
                            self.two_phase_report = Some(report);
                        }
                        Err(error) => {
                            self.corpus_training_status =
                                format!("Two-phase corpus training failed: {error}");
                            self.corpus_training_progress = None;
                            self.two_phase_report = None;
                        }
                    }
                }
                Ok(AppEvent::SeedOptimizerProgress(status)) => {
                    self.seed_optimizer_status = status;
                }
                Ok(AppEvent::SeedOptimizerComparison(result)) => {
                    self.corpus_training_running = false;
                    self.corpus_training_cancel = None;
                    match *result {
                        Ok(report) => {
                            if report.cancelled {
                                let status = format!(
                                    "Comparison stopped after {} complete candidate fit(s); partial results are labeled below. The active harness model was not changed.",
                                    report.total_candidate_fits
                                );
                                self.seed_optimizer_status = status.clone();
                                self.corpus_training_status = status;
                            } else {
                                let status = format!(
                                    "Comparison complete · {} complete candidate fit(s). The active harness model was not changed; choose a result below if you want to install it.",
                                    report.total_candidate_fits
                                );
                                self.seed_optimizer_status = status.clone();
                                self.corpus_training_status = status;
                            }
                            self.seed_optimizer_comparison = Some(report);
                        }
                        Err(error) => {
                            let status = format!(
                                "Seed comparison failed or stopped before the baseline completed: {error}"
                            );
                            self.seed_optimizer_status = status.clone();
                            self.corpus_training_status = status;
                        }
                    }
                }
                #[cfg(target_os = "android")]
                Ok(AppEvent::AndroidPicker { action, result }) => {
                    self.apply_android_picker_result(action, result);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.operation_status =
                        "Background task channel closed unexpectedly.".to_string();
                    break;
                }
            }
        }
        if self.assistant_busy()
            || self.benchmark_running
            || self.seed_search_running
            || self.streaming_running
            || self.hyperdimensional_running
            || self.lookup_running
            || self.spiking_running
            || self.micro_moe_running
            || self.reservoir_running
            || self.corpus_training_running
            || self.android_picker_is_running()
        {
            context.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn begin_confirmed_action(&mut self, confirmation: Confirmation) {
        match confirmation {
            Confirmation::DeleteSavedChat { id, .. } => self.delete_saved_chat(&id),
            Confirmation::ApplyPatch { root, patch } => {
                self.patch_apply_running = true;
                self.operation_status = "Applying the checked patch…".to_string();
                let sender = self.event_sender.clone();
                if let Err(error) = thread::Builder::new()
                    .name("seedcore-git-patch-apply".to_string())
                    .spawn(move || {
                        let result = agent::apply_git_patch(&root, &patch);
                        let _ = sender.send(AppEvent::PatchApplied(result));
                    })
                {
                    self.patch_apply_running = false;
                    self.operation_status = format!("Could not start patch application: {error}");
                }
            }
        }
    }

    fn render_confirmation(&mut self, context: &egui::Context) {
        let Some(confirmation) = self.confirmation.take() else { return; };
        let title = match &confirmation {
            Confirmation::ApplyPatch { .. } => "Confirm project action",
            Confirmation::DeleteSavedChat { .. } => "Delete saved chat?",
        };
        let mut open = true;
        let mut confirmed = false;
        let mut dismiss = false;
        egui::Window::new(title)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(context, |ui| {
                match &confirmation {
                    Confirmation::ApplyPatch { root, .. } => {
                        ui.label("This will write the currently checked diff into the project folder:");
                        ui.monospace(root.display().to_string());
                        ui.label("Git will re-check it immediately before applying. Review the diff above first.");
                    }
                    Confirmation::DeleteSavedChat { title, .. } => {
                        ui.label(egui::RichText::new(title.as_str()).strong());
                        ui.label("This removes the conversation and its saved messages from this device. This cannot be undone.");
                    }
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let confirm = match &confirmation {
                        Confirmation::ApplyPatch { .. } => ui.button("Confirm and continue"),
                        Confirmation::DeleteSavedChat { .. } => ui.add(
                            egui::Button::new("Delete chat").fill(egui::Color32::from_rgb(130, 48, 55)),
                        ),
                    };
                    if confirm.clicked() { confirmed = true; dismiss = true; }
                    if ui.button("Cancel").clicked() { dismiss = true; }
                });
            });
        if confirmed {
            self.begin_confirmed_action(confirmation);
        } else if open && !dismiss {
            self.confirmation = Some(confirmation);
        }
    }

    fn accept_dropped_corpus_source(&mut self, context: &egui::Context) {
        if self.main_tab != MainTab::TrainingStudio || self.corpus_training_running {
            return;
        }
        let dropped_path = context.input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .find_map(|file| file.path.clone())
        });
        if let Some(path) = dropped_path {
            self.corpus_path = path.display().to_string();
            self.preview_corpus_source();
        }
    }

    fn composer_attachment_slot(
        &mut self,
        media: ConditioningMedia,
    ) -> (&mut String, &mut String) {
        match media {
            ConditioningMedia::Image => {
                (&mut self.assistant_image_path, &mut self.assistant_image_status)
            }
            ConditioningMedia::Audio => {
                (&mut self.assistant_audio_path, &mut self.assistant_audio_status)
            }
            ConditioningMedia::Video => {
                (&mut self.assistant_video_path, &mut self.assistant_video_status)
            }
        }
    }

    /// Non-empty composer attachments in image → audio → video order.
    fn composer_attachments(&self) -> Vec<(ConditioningMedia, String)> {
        [
            (ConditioningMedia::Image, self.assistant_image_path.trim()),
            (ConditioningMedia::Audio, self.assistant_audio_path.trim()),
            (ConditioningMedia::Video, self.assistant_video_path.trim()),
        ]
        .into_iter()
        .filter(|(_, path)| !path.is_empty())
        .map(|(media, path)| (media, path.to_string()))
        .collect()
    }

    fn set_composer_attachment(&mut self, media: ConditioningMedia, path: String) {
        let (slot, status) = self.composer_attachment_slot(media);
        *slot = path;
        *status = media.selected_status().to_string();
    }

    fn remove_composer_attachment(&mut self, media: ConditioningMedia) {
        let (slot, status) = self.composer_attachment_slot(media);
        slot.clear();
        *status = media.cleared_status().to_string();
    }

    fn clear_composer_attachments(&mut self) {
        for media in ConditioningMedia::ALL {
            self.remove_composer_attachment(media);
        }
    }

    #[cfg(not(target_os = "android"))]
    fn choose_composer_attachment(&mut self, media: ConditioningMedia) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title(format!("Attach a local {} file", media.label().to_lowercase()))
            .add_filter(media.label(), media.extensions())
            .pick_file()
        {
            self.set_composer_attachment(media, path.to_string_lossy().into_owned());
        }
    }

    fn accept_dropped_assistant_media(&mut self, context: &egui::Context) {
        if self.main_tab != MainTab::Assistant || self.assistant_busy() {
            return;
        }
        let dropped_paths = context.input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .filter_map(|file| file.path.clone())
                .collect::<Vec<_>>()
        });
        for path in dropped_paths {
            if let Some(media) = ConditioningMedia::from_path(&path) {
                self.set_composer_attachment(media, path.display().to_string());
            }
        }
    }

    fn preview_corpus_source(&mut self) {
        let path = self.corpus_path.trim();
        if path.is_empty() {
            self.corpus_status =
                "Enter or drop a local text-file or folder path first.".to_string();
            return;
        }
        let source = match training::read_corpus_source(&PathBuf::from(path)) {
            Ok(source) => source,
            Err(error) => {
                self.corpus_preview.clear();
                self.corpus_status = error;
                return;
            }
        };
        let text = String::from_utf8_lossy(&source.bytes);
        let line_count = text.lines().count();
        let word_count = text.split_whitespace().count();
        self.corpus_preview = text.chars().take(3_000).collect();
        self.corpus_status = format!(
            "Previewed {} bytes from {} file(s) · {} directories scanned · {line_count} lines · {word_count} whitespace-delimited tokens{} · training rereads the same bounded source.",
            source.bytes.len(),
            source.files_read,
            source.directories_scanned,
            if source.truncated { " · scan/source reached a safety limit" } else { "" }
        );
    }

    fn render_architecture_designer(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.heading("Architecture designer · target layer interleaver");
            ui.label("Arrange the runnable path: Character embedding → 1–8 ordered recurrent blocks (including ROSA) → seeded ternary readout. The Up/Down controls set deterministic order. SuLoRA may be inserted once after any recurrence block so later blocks consume its residual; legacy seeded and source-faithful MoSLoRA A-W-B adapters remain post-stack, and SuLoRA after another adapter keeps terminal behavior. Duplicates, other misplaced adapters, and unsupported included components block training. SuLoRA uses a frozen seeded rank-r input basis, a trainable output-subspace bank and sequence-mean top-r router; hard route identities are locally constant while softmax gradients remain active. Its single shared basis and vector-valued experts are bounded project simplifications, not a canonical paper reproduction. MoSLoRA computes h + (alpha/rank)·B(W(Ah)). These layers train through staged CPU BPTT and bounded procedural TTT; legacy post-stack ROSA remains separate for old checkpoints. This subset does not complete canonical TTT-E2E or full Chimera.");
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("architecture-layer-kind")
                    .selected_text(self.architecture_draft.new_layer_kind.label())
                    .show_ui(ui, |ui| {
                        for kind in architecture::LayerKind::ALL {
                            ui.selectable_value(
                                &mut self.architecture_draft.new_layer_kind,
                                kind,
                                kind.label(),
                            );
                        }
                    });
                if ui
                    .add_enabled(
                        self.architecture_draft.layers.len()
                            < architecture::ArchitectureDraft::MAX_LAYERS,
                        egui::Button::new("Add layer to draft"),
                    )
                    .clicked()
                {
                    self.architecture_draft
                        .add_layer(self.architecture_draft.new_layer_kind);
                }
                if ui.button("Reset to runnable preset").clicked() {
                    self.architecture_draft = architecture::ArchitectureDraft::default();
                }
                if ui.button("Use Chimera starter stack").clicked() {
                    self.architecture_draft = architecture::ArchitectureDraft::chimera_starter();
                }
            });
                            ui.small("The starter composes project-defined State Matrix → LIV → TTT-E2E Hidden State → SuLoRA → ROSA recurrence → Gated DeltaNet. SuLoRA is applied after the third recurrent block, so ROSA and Gated DeltaNet consume its residual; ROSA's hard suffix-automaton route then adds its learned binary embedding before Gated DeltaNet. The TTT hidden-state layer is a project-defined trainable recurrence inspired at a high level by RWKV-7, not a standalone RWKV layer or canonical TTT-E2E. Its GUI rate initializes a bounded effective rate that participates in full-stack support/query updates and outer meta-learning; that procedural method remains separate from the token-local state update.");
            ui.small("TTT's inner/outer path spans continuous readout, observed embeddings, every configured recurrence block and enabled adapter; present-media projectors join media episodes. Inactive rows can stay unchanged. Seeds, fixed settings, SuLoRA's frozen basis and hard ROSA/SuLoRA route choices are not differentiated; ROSA's learned embeddings are. Inference adapts a temporary clone from up to seven prompt pairs.");

            let order = self
                .architecture_draft
                .included_layers()
                .map(|layer| layer.kind.label())
                .collect::<Vec<_>>()
                .join("  →  ");
            ui.monospace(if order.is_empty() {
                "(no layers included in design)".to_string()
            } else {
                order
            });
            ui.add_space(4.0);

            let mut move_request = None;
            let mut remove_request = None;
            let layer_count = self.architecture_draft.layers.len();
            for (index, layer) in self.architecture_draft.layers.iter_mut().enumerate() {
                let kind = layer.kind;
                ui.push_id(("architecture-layer", index), |ui| {
                    ui.group(|ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(format!("{:02}. {}", index + 1, kind.label()));
                            if kind.is_in_current_build() {
                                ui.colored_label(
                                    egui::Color32::from_rgb(120, 205, 145),
                                    "component in current build",
                                );
                            } else {
                                ui.colored_label(
                                    egui::Color32::from_rgb(244, 190, 90),
                                    "design-only · not trained",
                                );
                            }
                            ui.checkbox(&mut layer.included_in_design, "Include in target design");
                            if ui.add_enabled(index > 0, egui::Button::new("Up")).clicked() {
                                move_request = Some((index, -1));
                            }
                            if ui
                                .add_enabled(
                                    index + 1 < layer_count,
                                    egui::Button::new("Down"),
                                )
                                .clicked()
                            {
                                move_request = Some((index, 1));
                            }
                            if ui.button("Remove").clicked() {
                                remove_request = Some(index);
                            }
                        });
                        ui.small(kind.description());
                        ui.horizontal_wrapped(|ui| {
                            let (width_label, width_limit) = match kind {
                                architecture::LayerKind::CharacterEmbedding => (
                                    "embedding dims",
                                    architecture::MAX_RUNNABLE_EMBEDDING_DIM,
                                ),
                                architecture::LayerKind::VanillaTanhRnn
                                | architecture::LayerKind::Rosa
                                | architecture::LayerKind::StateMatrix
                                | architecture::LayerKind::LivConvolution
                                | architecture::LayerKind::TttE2e
                                | architecture::LayerKind::GatedDeltaNet => (
                                    "hidden units",
                                    architecture::MAX_RUNNABLE_HIDDEN_DIM,
                                ),
                                architecture::LayerKind::SeededTernaryReadout => (
                                    "readout rank",
                                    architecture::MAX_RUNNABLE_READOUT_RANK,
                                ),
                                _ => ("target width", architecture::ArchitectureDraft::MAX_WIDTH),
                            };
                            if kind == architecture::LayerKind::Rosa {
                                ui.small("channels inherited from the recurrence width");
                            } else if matches!(
                                kind,
                                architecture::LayerKind::SubspaceLora
                                    | architecture::LayerKind::SuLora
                                    | architecture::LayerKind::MosLora
                            ) {
                                ui.small("input/output width inherited from the recurrence width");
                            } else {
                                ui.add(
                                    egui::DragValue::new(&mut layer.width)
                                        .range(1..=width_limit)
                                        .prefix(format!("{width_label}: ")),
                                    );
                            }
                            if kind == architecture::LayerKind::Rosa {
                                ui.add(
                                    egui::DragValue::new(
                                        &mut layer.rosa_input_gradient_tau_micros,
                                    )
                                    .range(
                                        crate::rosa::MIN_ROSA_INPUT_GRADIENT_TAU_MICROS
                                            ..=crate::rosa::MAX_ROSA_INPUT_GRADIENT_TAU_MICROS,
                                    )
                                    .prefix("tau floor (×1e-6): "),
                                );
                                ui.small(format!(
                                    "effective tau: {:.4} (default 0.001; controls only the counterfactual input-gradient floor)",
                                    layer.rosa_input_gradient_tau_micros as f32 / 1_000_000.0
                                ));
                            }
                            if kind == architecture::LayerKind::StateMatrix {
                                ui.small("Matrix size follows the shared hidden width. The project-defined recurrence learns its sequence-local matrix, input-conditioned retention, rank-one write, query, and readout; Mamba 1/2/3 are inspiration only.");
                            }
                            if kind == architecture::LayerKind::LivConvolution {
                                ui.add(
                                    egui::DragValue::new(&mut layer.liv_convolution_width)
                                        .range(
                                            architecture::MIN_LIV_CONVOLUTION_WIDTH
                                                ..=architecture::MAX_LIV_CONVOLUTION_WIDTH,
                                        )
                                        .prefix("causal kernel width: "),
                                );
                                ui.small("Default 3 (LFM2 short-convolution setting); wider values are bounded prototype extensions.");
                            }
                            if kind == architecture::LayerKind::TttE2e {
                                ui.add(
                                    egui::DragValue::new(
                                        &mut layer.ttt_hidden_state_config.inner_learning_rate_micros,
                                    )
                                    .range(
                                        architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS
                                            ..=architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS,
                                    )
                                    .prefix("initial update rate (×1e-6): "),
                                );
                                ui.small(format!(
                                    "Initial value {:.3}; training meta-learns a bounded per-layer effective rate. Fast state is seed-initialized per sequence and discarded at the end.",
                                    layer.ttt_hidden_state_config.inner_learning_rate_micros as f32 / 1_000_000.0
                                ));
                            }
                            if kind == architecture::LayerKind::SubspaceLora {
                                ui.add(
                                    egui::DragValue::new(&mut layer.lora_rank)
                                        .range(1..=architecture::ArchitectureDraft::MAX_LORA_RANK)
                                        .prefix("rank per branch: "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut layer.seed_count)
                                        .range(
                                            0..=architecture::ArchitectureDraft::MAX_SEEDS_PER_ADAPTER,
                                        )
                                        .prefix("branches / seed slots: "),
                                );
                            }
                            if kind == architecture::LayerKind::MosLora {
                                ui.add(
                                    egui::DragValue::new(&mut layer.lora_rank)
                                        .range(1..=moslora::MAX_RUNNABLE_MOSLORA_RANK)
                                        .prefix("rank: "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut layer.lora_alpha)
                                        .range(1..=moslora::MAX_RUNNABLE_MOSLORA_ALPHA)
                                        .prefix("LoRA alpha: "),
                                );
                            }
                            if kind == architecture::LayerKind::SuLora {
                                ui.add(
                                    egui::DragValue::new(&mut layer.lora_rank)
                                        .range(1..=sulora::MAX_RUNNABLE_SULORA_RANK)
                                        .prefix("top-r / basis rank: "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut layer.sulora_expert_count)
                                        .range(
                                            (layer.lora_rank + 1)
                                                ..=sulora::MAX_RUNNABLE_SULORA_EXPERTS,
                                        )
                                        .prefix("candidate experts: "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut layer.lora_alpha)
                                        .range(1..=sulora::MAX_RUNNABLE_SULORA_ALPHA)
                                        .prefix("SuLoRA alpha: "),
                                );
                            }
                        });
                    });
                });
            }
            if let Some((index, offset)) = move_request {
                self.architecture_draft.move_layer(index, offset);
            }
            if let Some(index) = remove_request {
                self.architecture_draft.remove_layer(index);
            }

            ui.separator();
            ui.small(format!(
                "Legacy seeded-branch count in this draft: {} · target limit {}. The legacy adapter supports {} branches, rank ≤ {}, and is not canonical Subspace-LoRA. SuLoRA is separately bounded to rank ≤ {}, experts ≤ {}, and alpha ≤ {}; its frozen basis is not trainable. It can be inserted after a recurrence block so following blocks consume it, or remain terminal after another adapter. MoSLoRA is a distinct A-W-B adapter (rank ≤ {}, alpha ≤ {}). ROSA is a recurrence block; older post-stack ROSA checkpoint tensors remain separate.",
                self.architecture_draft.total_included_lora_seeds(),
                architecture::ArchitectureDraft::MAX_SEEDS_PER_ADAPTER,
                architecture::ArchitectureDraft::MAX_RUNNABLE_ADAPTER_SEEDS,
                architecture::ArchitectureDraft::MAX_RUNNABLE_ADAPTER_RANK,
                sulora::MAX_RUNNABLE_SULORA_RANK,
                sulora::MAX_RUNNABLE_SULORA_EXPERTS,
                sulora::MAX_RUNNABLE_SULORA_ALPHA,
                moslora::MAX_RUNNABLE_MOSLORA_RANK,
                moslora::MAX_RUNNABLE_MOSLORA_ALPHA
            ));
            if let Some(shape) = self.architecture_draft.runnable_architecture()
            {
                let mixer_stack = shape
                    .mixer_kinds
                    .iter()
                    .map(|kind| match kind {
                        architecture::RunnableMixerKind::TanhRnn => "tanh-RNN",
                        architecture::RunnableMixerKind::StateMatrix => "Chimera State Matrix",
                        architecture::RunnableMixerKind::LivConvolution => "LIV convolution",
                        architecture::RunnableMixerKind::TttE2eHiddenState => "TTT-E2E Hidden State",
                        architecture::RunnableMixerKind::GatedDeltaNet => "Gated DeltaNet",
                        architecture::RunnableMixerKind::Rosa => "ROSA recurrence",
                        architecture::RunnableMixerKind::JepaPredictor => "JEPA latent predictor",
                    })
                    .collect::<Vec<_>>()
                    .join(" → ");
                let adapters = shape
                    .adapter_order
                    .iter()
                    .map(|kind| match kind {
                        architecture::PostStackAdapterKind::SeededLegacy => {
                            let config = shape.adapter.expect("configured seeded adapter");
                            format!(
                                "{} {}×rank-{}",
                                kind.label(),
                                config.seed_count,
                                config.rank
                            )
                        }
                        architecture::PostStackAdapterKind::Rosa => kind.label().to_string(),
                        architecture::PostStackAdapterKind::MosLora => {
                            let config = shape.moslora_adapter.expect("configured MoSLoRA adapter");
                            format!(
                                "{} rank-{} alpha-{}",
                                kind.label(),
                                config.rank,
                                config.alpha
                            )
                        }
                        architecture::PostStackAdapterKind::SuLora => {
                            let config = shape.sulora_adapter.expect("configured SuLoRA adapter");
                            format!(
                                "{} rank-{} experts-{} alpha-{}",
                                kind.label(),
                                config.rank,
                                config.expert_count,
                                config.alpha
                            )
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" → ");
                let adapter_path = if adapters.is_empty() {
                    String::new()
                } else {
                    format!(" → adapters [{adapters}]")
                };
                ui.colored_label(
                    egui::Color32::from_rgb(120, 205, 145),
                    format!("Runnable staged path: {}-D embedding → {}-wide ordered stack [{mixer_stack}]{adapter_path} → rank-{} seeded readout.", shape.embedding_dim, shape.hidden_dim, shape.readout_rank),
                );
            } else {
                ui.colored_label(
                    egui::Color32::from_rgb(244, 190, 90),
                    "Not runnable by the current trainer. Restore the supported order and dimensions: SuLoRA may follow a recurrence block, while legacy seeded and MoSLoRA adapters remain post-stack; include each adapter at most once before readout or exclude unimplemented layers.",
                );
            }
        });
    }

    fn render_training_studio(&mut self, ui: &mut egui::Ui) {
        ui.heading("Training Studio · seeds, data, and kernels");
        ui.label("This is the in-app control room for the procedural-weight research path. The corpus-trained model here is the same and only model used by the Assistant for both coding and general questions; the XOR seed search is a separate toy.");
        ui.small("The staged trainer runs the selected architecture with manual CPU BPTT: 1–8 ordered tanh-RNN, project-defined State Matrix, LIV-convolution, TTT-E2E Hidden State, projected Gated DeltaNet, ROSA recurrence, and/or the causal JEPA-inspired latent predictor. SuLoRA may be inserted after a recurrence block so later blocks consume its residual; supported legacy seeded and MoSLoRA adapters remain post-stack. Fresh sessions select the editable Chimera starter: project-defined State Matrix → LIV → TTT-E2E Hidden State → SuLoRA → ROSA → Gated DeltaNet → JEPA-inspired predictor.");
        ui.small("All continuous recurrence tensors and trainable adapter tensors, including in-stack SuLoRA's router/output bank and ROSA's two learned embeddings, participate in ordinary BPTT and the separate bounded support/query TTT inner/outer gradients. SuLoRA/ROSA hard route identities remain locally constant in meta-learning; ROSA's counterfactual input-gradient estimator remains in CPU BPTT. TTT-E2E Hidden State is a project-defined sequence-local fast-state recurrence, not canonical/full TTT-E2E or a standalone RWKV layer; RWKV-7 is inspiration only. Checkpoint schema v33 stores the JEPA predictor tensors; v1–v32 remain loadable, with old boundary-less SuLoRA checkpoints keeping terminal behavior. Standalone RWKV payloads are rejected. GPU inference uses selected kernels when available. Training has partial hardware-GPU paths for output-head d(logits) and prepared-gradient optimizer work; the remaining active component and recurrent BPTT gradients stay on CPU. This host's llvmpipe is software execution, not RTX 3070 validation. End-to-end streamed generation is not included.");
        ui.colored_label(
            egui::Color32::from_rgb(244, 190, 90),
            "This context-aware procedural model powers the harness, but it is still not capable coding or Q&A AI; it does not prove zero physical RAM or target-laptop performance.",
        );
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("Corpus intake · bounded local files and folders");
            ui.label("Enter a local file/folder path or drop one onto this tab. The scanner selects code, text, Markdown and documentation files; it skips symlinks and common build/dependency folders, scans at most 128 files across 64 directories (depth 8, 256 entries per directory), reads at most 1 MiB total, and never modifies source files.");
            ui.horizontal(|ui| {
                ui.label("File or folder");
                ui.add(egui::TextEdit::singleline(&mut self.corpus_path)
                    .hint_text("/path/to/code-or-docs-folder")
                    .desired_width(520.0));
                if ui.button("Preview source").clicked() {
                    self.preview_corpus_source();
                }
            });
            ui.small(&self.corpus_status);
            if !self.corpus_preview.is_empty() {
                egui::CollapsingHeader::new("Read-only sample (first 3,000 characters)")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.add(egui::TextEdit::multiline(&mut self.corpus_preview)
                            .desired_rows(6)
                            .code_editor()
                            .interactive(false));
                    });
            }
        });
        ui.add_space(8.0);
        self.render_architecture_designer(ui);
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("Train on corpus · seeded ternary basis + learned subspace");
            ui.label("This basic Train on corpus path fits the legacy character-level hashed-context model: the seed generates a fixed ternary readout, while SGD learns its per-context coefficients and output bias. The separate two-phase panel below trains the selected character embedding, an editable ordered composition of 1–8 tanh-RNN, project-defined State Matrix, LIV, and/or projected Gated DeltaNet blocks at a shared hidden width, and readout rank with manual BPTT before optional procedural seed evolution. Width-compatible blocks use a residual skip; the optional seeded adapter follows the full composition.");
            let can_train_new = !self.corpus_training_running
                && !self.token_projection_benchmark_running
                && !self.token_projection_cache_budget_benchmark_running
                && !self.incremental_generation_benchmark_running
                && !self.supervised_generation_evaluation_running
                && !self.corpus_path.trim().is_empty();
            let bpe_checkpoint_loaded = self
                .trained_model
                .as_ref()
                .is_some_and(|model| model.tokenizer.is_some());
            let can_continue = can_train_new
                && self
                    .trained_model
                    .as_ref()
                    .is_some_and(|model| model.tokenizer.is_none());
            ui.horizontal_wrapped(|ui| {
                ui.label("Basis seed (hex)");
                ui.add_enabled(!self.corpus_training_running, egui::TextEdit::singleline(&mut self.corpus_training_seed).desired_width(130.0));
                ui.add_enabled_ui(!self.corpus_training_running, |ui| {
                    ui.add(egui::Slider::new(&mut self.corpus_training_epochs, 1..=40).text("epochs"));
                    ui.add(egui::Slider::new(&mut self.corpus_training_context_length, 1..=8).text("context chars"));
                    ui.add(egui::Slider::new(&mut self.corpus_training_learning_rate, 0.001..=0.5).step_by(0.001).text("learning rate"));
                });
                if ui.add_enabled(can_train_new, egui::Button::new("Train new model")).clicked() {
                    self.spawn_corpus_training();
                }
                if ui.add_enabled(can_continue, egui::Button::new("Continue current model")).clicked() {
                    self.spawn_corpus_continuation();
                }
                if self.corpus_training_running && !self.corpus_training_is_tokenized {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    let button_text = if cancellation_requested {
                        "Cancellation requested…"
                    } else {
                        "Cancel after current epoch"
                    };
                    if ui
                        .add_enabled(
                            !cancellation_requested,
                            egui::Button::new(button_text),
                        )
                        .clicked()
                    {
                        self.request_corpus_training_cancel();
                    }
                }
            });
            if bpe_checkpoint_loaded {
                ui.small("This checkpoint uses BPE tokens. The character-level continuation control above is disabled; use the dedicated BPE training panel below to continue token-level training.");
            } else {
                ui.small("The context slider and seed are for a new model. Continuing preserves the current model's seed, vocabulary, context, and learned parameters; unseen characters map to <unk>. This plain SGD loop has no optimizer buffers to save.");
            }
            ui.small("Cancellation is cooperative: the active epoch finishes first, so the resulting weights always correspond to a complete epoch. A cancellation before the first epoch leaves the current model unchanged.");
            ui.label(&self.corpus_training_status);
            if let Some(progress) = &self.corpus_training_progress {
                ui.add(egui::ProgressBar::new(progress.epoch as f32 / progress.epochs as f32).show_percentage());
            }
            if let Some(report) = &self.corpus_training_report {
                ui.separator();
                ui.monospace(format!("{} epochs   •   Train cross-entropy: {:.3} → {:.3}   •   Held-out loss: {:.3} → {:.3} / {:.1}% next-character accuracy", report.epochs_completed, report.initial_train_loss, report.final_train_loss, report.initial_validation_loss, report.final_validation_loss, report.final_validation_accuracy_percent));
                ui.monospace(format!("{} train / {} held-out examples   •   vocab {}   •   context {} chars / {} buckets   •   basis rank {}   •   {} · {} learned scalars ({} f32 bytes)   •   readout generator seed 8 B (+ optional layer-local projection seeds)", report.training_examples, report.validation_examples, report.model.vocabulary.len(), report.model.context_length, report.model.context_buckets, report.model.rank, report.model.architecture_label(), report.model.parameter_count(), report.model.parameter_count() * std::mem::size_of::<f32>()));
                let storage = report.model.seed_weight_storage_profile();
                ui.small(format!(
                    "Full logical seed-generated readout: {} distinct ternary values can be reconstructed on demand from a {} B seed; no basis matrix is stored ({} B f32 or {} B packed at five trits/byte if materialized).",
                    storage.generated_readout_trits,
                    storage.seed_payload_bytes,
                    storage.readout_dense_f32_equivalent_bytes,
                    storage.readout_packed_ternary_equivalent_bytes
                ));
                if storage.generated_tanh_rnn_projection_weights > 0 {
                    ui.small(format!(
                        "Experimental tanh-RNN projections: {} base weights regenerated from {} B of layer seeds; trainable residual factors use {} B f32. Dense matrices are {} B versus {} B raw compact payload; each compact sequence pass temporarily materializes the dense-equivalent cache for reuse (metadata/allocator overhead excluded).",
                        storage.generated_tanh_rnn_projection_weights,
                        storage.tanh_rnn_projection_seed_bytes,
                        storage.tanh_rnn_projection_residual_f32_bytes,
                        storage.tanh_rnn_projection_dense_f32_equivalent_bytes,
                        storage.tanh_rnn_projection_compact_payload_bytes
                    ));
                }
                ui.small(format!(
                    "Direct learned f32 tensor payload: {} B readout coefficients/bias + {} B embeddings/recurrent/adapters/media projectors = {} B total. Payload estimate only; excludes vocabulary, JSON/checkpoint overhead, activations/hidden state, runtime, allocator, and OS memory.",
                    storage.learned_readout_f32_bytes,
                    storage.learned_other_f32_bytes,
                    storage.learned_total_f32_bytes
                ));
                let trajectory = report.history.iter().step_by((report.history.len() / 12).max(1)).map(|point| format!("{}:{:.2}/{:.2}", point.epoch, point.train_loss, point.validation_loss)).collect::<Vec<_>>().join("   ");
                ui.small(format!("Epoch: train/held-out loss · {trajectory}"));
                if let Some(last) = report.history.last() {
                    ui.small(format!(
                        "Measured CPU throughput proxy: {:.1} training examples/s after {:.2}s; examples are next-character targets, not tokenizer tokens. VRAM telemetry is unavailable in this CPU-only prototype.",
                        last.training_examples_per_second, last.elapsed_seconds
                    ));
                }
                ui.small(format!("Corpus: {} bytes from {} file(s){} · checkpoint includes all learned readout/recurrent parameters; it is not seed-only.", report.source_bytes_read, report.source_files_read, if report.source_truncated { " (bounded scan/source truncated)" } else { "" }));
            }
            let model_summary = self.trained_model.as_ref().map(|model| (
                model.seed,
                model.vocabulary.len(),
                model.context_length,
                model.context_buckets,
                model.parameter_count(),
            ));
            if let Some((seed, vocabulary_size, context_length, context_buckets, parameter_count)) = model_summary {
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.checkpoint_path).hint_text("/path/to/model.seedcore.json").desired_width(430.0));
                    if ui.add_enabled(!self.corpus_training_running, egui::Button::new("Save checkpoint")).clicked() {
                        self.save_training_checkpoint();
                    }
                    if ui.add_enabled(!self.corpus_training_running, egui::Button::new("Load checkpoint")).clicked() {
                        self.load_training_checkpoint();
                    }
                });
                let architecture = self
                    .trained_model
                    .as_ref()
                    .map(|model| model.architecture_label())
                    .unwrap_or_else(|| "unknown model".to_string());
                let context_unit = if self
                    .trained_model
                    .as_ref()
                    .is_some_and(|model| model.tokenizer.is_some())
                {
                    "tokens"
                } else {
                    "characters"
                };
                ui.small(format!("In-memory {architecture}: seed {seed:016x} · {vocabulary_size} vocabulary symbols · {context_length} {context_unit} context / {context_buckets} buckets · {parameter_count} learned scalars"));
                if let Some(model) = self.trained_model.as_ref() {
                    let storage = model.seed_weight_storage_profile();
                    ui.small(format!(
                        "Current parameter split: {} seed-generated readout trits ({} B seed; {} B f32-equivalent) · {} B learned f32 tensors. Embeddings and all non-tanh recurrence tensors remain explicit learned values.",
                        storage.generated_readout_trits,
                        storage.seed_payload_bytes,
                        storage.readout_dense_f32_equivalent_bytes,
                        storage.learned_total_f32_bytes
                    ));
                    if storage.generated_tanh_rnn_projection_weights > 0 {
                        ui.small(format!(
                            "Seeded tanh-RNN matrices: {} generated weights · {} B seeds + {} B learned residual factors = {} B raw payload; dense equivalent {} B. Compact forward temporarily caches that dense-equivalent matrix payload per sequence.",
                            storage.generated_tanh_rnn_projection_weights,
                            storage.tanh_rnn_projection_seed_bytes,
                            storage.tanh_rnn_projection_residual_f32_bytes,
                            storage.tanh_rnn_projection_compact_payload_bytes,
                            storage.tanh_rnn_projection_dense_f32_equivalent_bytes
                        ));
                    }
                    let report = model.procedural_storage_report();
                    let manifest_names = report
                        .manifest
                        .entries
                        .iter()
                        .map(|entry| entry.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    ui.small(format!(
                        "Procedural manifest (v{}): {} tensors / {} logical weights [{}] · {} B seed payload · {} B packed/procedural bytes · {} B dense-f32 equivalent (reconstruct-on-demand view; excludes runtime/metadata).",
                        report.manifest.schema_version,
                        report.manifest.entries.len(),
                        report.manifest.total_logical_weight_count(),
                        manifest_names,
                        report.procedural_seed_payload_bytes,
                        report.procedural_packed_or_dense_bytes,
                        report.procedural_dense_f32_equivalent_bytes,
                    ));
                    let budget_plan = report.manifest.plan_for_budget(256);
                    ui.small(format!(
                        "Compute-for-memory budget plan (@256 B/entry): max transient {} B · total transient {} B across {} planned tensors (row-block reconstruction).",
                        budget_plan.max_transient_buffer_bytes(),
                        budget_plan.total_transient_buffer_bytes(),
                        budget_plan.entries.len(),
                    ));
                }
            } else {
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.checkpoint_path).hint_text("/path/to/model.seedcore.json").desired_width(430.0));
                    ui.add_enabled(false, egui::Button::new("Save checkpoint"));
                    if ui.add_enabled(!self.corpus_training_running, egui::Button::new("Load checkpoint")).clicked() {
                        self.load_training_checkpoint();
                    }
                });
            }
            ui.small(&self.checkpoint_status);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        self.trained_model.is_some() && !self.corpus_training_running,
                        egui::Button::new("Pin current model"),
                    )
                    .clicked()
                {
                    self.pin_current_model();
                }
                if ui
                    .add_enabled(
                        self.pinned_model.is_some() && !self.corpus_training_running,
                        egui::Button::new("Roll back to pinned model"),
                    )
                    .clicked()
                {
                    self.rollback_to_pinned_model();
                }
                if ui
                    .add_enabled(
                        self.pinned_model.is_some() && !self.corpus_training_running,
                        egui::Button::new("Clear pin"),
                    )
                    .clicked()
                {
                    self.clear_model_pin();
                }
            });
            ui.small(&self.model_pin_status);
            ui.small("This pin is an in-memory snapshot for this app session only. The separate persistent snapshot history below survives app restarts and never overwrites earlier versions.");
            ui.separator();
            ui.label("Persistent rollback snapshots · versioned JSON");
            ui.small("Enter a base filename. Each save creates a new numbered file beside it (for example model-pin.json, model-pin.v2.json). Restore latest explicitly replaces only the active in-memory model; it does not alter the session pin or the saved snapshots. Re-enter the same base filename after restarting to restore its latest version.");
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled(
                    !self.corpus_training_running,
                    egui::TextEdit::singleline(&mut self.persistent_pin_path)
                        .hint_text("/path/to/model-pin.json")
                        .desired_width(390.0),
                );
                if ui
                    .add_enabled(
                        self.trained_model.is_some() && !self.corpus_training_running,
                        egui::Button::new("Save new snapshot version"),
                    )
                    .clicked()
                {
                    self.save_persistent_model_snapshot();
                }
                if ui
                    .add_enabled(
                        !self.corpus_training_running
                            && !self.persistent_pin_path.trim().is_empty(),
                        egui::Button::new("Restore latest snapshot"),
                    )
                    .clicked()
                {
                    self.restore_latest_persistent_model_snapshot();
                }
            });
            ui.small(&self.persistent_pin_status);
            ui.separator();
            ui.label("Local Skill Library · versioned model snapshots");
            ui.small("Lock Skill saves a versioned snapshot of the complete active model: seed, vocabulary/context, learned readout and, for recurrent models, embeddings and mixer weights. It is still only a model snapshot—not an executable skill, Auto-Learn result, or compiler/linter/browser-QA-validated artifact.");
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled(
                    !self.corpus_training_running,
                    egui::TextEdit::singleline(&mut self.skill_name)
                        .hint_text("e.g. rust-code-helper")
                        .desired_width(220.0),
                );
                if ui
                    .add_enabled(
                        self.trained_model.is_some() && !self.corpus_training_running,
                        egui::Button::new("Lock Skill · model snapshot"),
                    )
                    .clicked()
                {
                    self.lock_current_skill_snapshot();
                }
                if ui
                    .add_enabled(
                        !self.corpus_training_running && !self.skill_name.trim().is_empty(),
                        egui::Button::new("Load latest by name"),
                    )
                    .clicked()
                {
                    self.load_latest_skill_snapshot();
                }
                if ui.button("Refresh library").clicked() {
                    self.refresh_skill_library();
                }
            });
            ui.small(&self.skill_library_status);
            ui.small(&self.skill_library_names);
            let can_predict = self.trained_model.is_some() && !self.corpus_training_running;
            let token_model = self
                .trained_model
                .as_ref()
                .is_some_and(|model| model.tokenizer.is_some());
            let prediction_kind = if token_model { "token" } else { "character" };
            let context_unit = if token_model { "tokens" } else { "chars" };
            let mut predict_requested = false;
            let prediction_hint = format!(
                "Type context; last {} {context_unit} are used",
                self.trained_model
                    .as_ref()
                    .map_or(self.corpus_training_context_length, |model| model.context_length)
            );
            ui.horizontal(|ui| {
                ui.add_enabled(can_predict, egui::TextEdit::singleline(&mut self.prediction_context).hint_text(prediction_hint).desired_width(360.0));
                if ui.add_enabled(can_predict, egui::Button::new(format!("Predict next {prediction_kind}"))).clicked() {
                    predict_requested = true;
                }
            });
            if predict_requested {
                self.prediction_output = match self.trained_model.as_ref() {
                    Some(model) => {
                        let result = if model.tokenizer.is_some() {
                            training::predict_next_token(model, &self.prediction_context, 5)
                        } else {
                            training::predict_next_character(model, &self.prediction_context, 5)
                        };
                        match result {
                            Ok(predictions) => predictions.iter().map(|(token, probability)| format!("{token:?} {:.1}%", probability * 100.0)).collect::<Vec<_>>().join("   ·   "),
                            Err(error) => error,
                        }
                    }
                    None => "Train or load a model first.".to_string(),
                };
            }
            if !self.prediction_output.is_empty() {
                ui.small(format!("Top next-{prediction_kind} predictions: {}", self.prediction_output));
            }
            ui.small("The trainer above remains character-level; the separate BPE panel below provides from-scratch token training and continuation. Loaded BPE checkpoints use token-aware prediction and standard Assistant generation. Both paths are small next-symbol CPU prototypes, not useful coding or general-answer AI yet. There is no GPU/custom SIMD kernel, and this does not show that a seed alone encodes useful AI.");
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("Train a BPE token model · standalone from scratch");
            ui.label("This separate path learns a bounded Unicode-scalar BPE tokenizer from the chronological training prefix only, then trains a small recurrent next-token model. It uses 70/15/15 chronological train/validation/test splits, keeps case and punctuation, and writes the same v33 checkpoint format used by token-aware prediction and Assistant generation.");
            ui.small("Bounds: 1 MiB source snapshot, tokenizer fitting on at most 128 Ki Unicode scalars from the training prefix, at most 128 vocabulary symbols and 128 context tokens, and 1–40 epochs. Token continuation reuses the loaded tokenizer and learned weights. No imported weights are used; validation/test metrics are measurements on this corpus, not evidence of coding or chat capability.");
            let can_train_new = !self.corpus_training_running
                && !self.token_projection_benchmark_running
                && !self.token_projection_cache_budget_benchmark_running
                && !self.incremental_generation_benchmark_running
                && !self.supervised_generation_evaluation_running
                && !self.corpus_path.trim().is_empty();
            let has_bpe_model = self
                .trained_model
                .as_ref()
                .is_some_and(|model| model.tokenizer.is_some());
            let can_continue = can_train_new && has_bpe_model;
            let has_compact_bpe_model = self.trained_model.as_ref().is_some_and(|model| {
                model.tokenizer.is_some()
                    && model
                        .seed_weight_storage_profile()
                        .generated_tanh_rnn_projection_weights
                        > 0
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Initialization seed (hex)");
                ui.add_enabled(
                    !self.corpus_training_running,
                    egui::TextEdit::singleline(&mut self.corpus_training_seed).desired_width(130.0),
                );
                ui.add_enabled_ui(!self.corpus_training_running, |ui| {
                    ui.add(egui::Slider::new(&mut self.token_training_epochs, 1..=40).text("epochs"));
                    ui.add(egui::Slider::new(&mut self.token_training_context_length, 1..=training::MAX_TOKEN_CONTEXT_LENGTH).text("context tokens"));
                    ui.add(egui::Slider::new(&mut self.token_training_vocabulary_size, 2..=training::MAX_TOKEN_VOCABULARY_SIZE).text("vocabulary cap"));
                    ui.add(egui::Slider::new(&mut self.token_training_min_pair_frequency, 1..=8).text("minimum pair frequency"));
                    ui.add(egui::Slider::new(&mut self.token_training_learning_rate, 0.001..=0.5).step_by(0.001).text("learning rate"));
                    ui.checkbox(
                        &mut self.token_seeded_projection_enabled,
                        "PRNG-regenerated tanh-RNN bases (fresh models)",
                    );
                    if self.token_seeded_projection_enabled {
                        ui.add(egui::Slider::new(
                            &mut self.token_seeded_projection_rank,
                            1..=architecture::MAX_RUNNABLE_HIDDEN_DIM,
                        ).text("learned residual rank"));
                    }
                });
                if ui.add_enabled(can_train_new, egui::Button::new("Train new BPE model")).clicked() {
                    self.spawn_token_corpus_training();
                }
                if ui.add_enabled(can_continue, egui::Button::new("Continue loaded BPE model")).clicked() {
                    self.spawn_token_corpus_continuation();
                }
                if ui
                    .add_enabled(
                        has_compact_bpe_model
                            && !self.corpus_training_running
                            && !self.token_projection_benchmark_running
                            && !self.token_projection_cache_budget_benchmark_running
                            && !self.incremental_generation_benchmark_running
                            && !self.supervised_generation_evaluation_running,
                        egui::Button::new("Benchmark PRNG ↔ dense projection"),
                    )
                    .clicked()
                {
                    self.spawn_token_projection_benchmark();
                }
                ui.add_enabled_ui(
                    !self.corpus_training_running
                        && !self.token_projection_benchmark_running
                        && !self.token_projection_cache_budget_benchmark_running
                        && !self.incremental_generation_benchmark_running
                        && !self.supervised_generation_evaluation_running,
                    |ui| {
                        ui.add(
                            egui::Slider::new(
                                &mut self.token_projection_cache_budget_percent,
                                0..=100,
                            )
                            .text("projection-cache budget (%)"),
                        );
                    },
                );
                if has_compact_bpe_model {
                    if let Some(model) = self.trained_model.as_ref() {
                        let full_cache_bytes = model
                            .seed_weight_storage_profile()
                            .tanh_rnn_projection_dense_f32_equivalent_bytes;
                        let budget_percent = self.token_projection_cache_budget_percent.min(100);
                        let budget_bytes = full_cache_bytes.saturating_mul(budget_percent) / 100;
                        match training::estimate_tanh_rnn_projection_cache_budget(
                            model,
                            budget_bytes,
                        ) {
                            Ok(Some(estimate)) => {
                                let strategy = match estimate.strategy {
                                    training::TanhRnnProjectionGenerationStrategy::Cached => {
                                        "full cache"
                                    }
                                    training::TanhRnnProjectionGenerationStrategy::PartiallyCached => {
                                        "partial cache"
                                    }
                                    training::TanhRnnProjectionGenerationStrategy::OnDemand => {
                                        "on-demand"
                                    }
                                };
                                ui.small(format!(
                                    "Plan preview · {strategy} · {} B selected / {} B budget / {} B full estimate · cached layers {:?} · estimated work avoided {}/{} units per step. Work units are heuristic, not FLOPs/latency; payload excludes runtime memory.",
                                    estimate.selected_projection_cache_f32_bytes,
                                    estimate.projection_cache_budget_bytes,
                                    estimate.estimated_full_projection_cache_f32_bytes,
                                    estimate.cached_projection_layer_indices,
                                    estimate.estimated_projection_reconstruction_work_units_avoided_per_step,
                                    estimate.estimated_projection_reconstruction_work_units_per_step
                                ));
                            }
                            Ok(None) => {
                                ui.small(
                                    "Cache preview not applicable: requires a compact adapter-free all-tanh-RNN stack without TTT.",
                                );
                            }
                            Err(error) => {
                                ui.small(format!("Cache preview unavailable: {error}"));
                            }
                        }
                    }
                }
                if ui
                    .add_enabled(
                        has_compact_bpe_model
                            && !self.corpus_training_running
                            && !self.token_projection_benchmark_running
                            && !self.token_projection_cache_budget_benchmark_running
                            && !self.incremental_generation_benchmark_running
                            && !self.supervised_generation_evaluation_running,
                        egui::Button::new("Benchmark cache budget"),
                    )
                    .on_hover_text(
                        "Compare the selected percentage of dense projection-cache payload with a full-cache reference. Whole-layer selection may leave some budget unused; the report shows retained bytes and layer indices. Partial/on-demand runs are capped at eight passes; this is a local CPU diagnostic, not peak RAM.",
                    )
                    .clicked()
                {
                    self.spawn_token_projection_cache_budget_benchmark();
                }
                if ui
                    .add_enabled(
                        has_compact_bpe_model
                            && !self.corpus_training_running
                            && !self.token_projection_benchmark_running
                            && !self.token_projection_cache_budget_benchmark_running
                            && !self.incremental_generation_benchmark_running
                            && !self.supervised_generation_evaluation_running,
                        egui::Button::new("Sweep cache budgets · 0/25/50/75/100%"),
                    )
                    .on_hover_text(
                        "Run a bounded five-point comparison at 0%, 25%, 50%, 75%, and 100% of dense-equivalent projection payload. The sweep shares one full-cache reference; each point uses up to eight passes. Timings are local CPU diagnostics; the budgets do not cap peak RAM.",
                    )
                    .clicked()
                {
                    self.spawn_token_projection_cache_budget_sweep();
                }
                if ui
                    .add_enabled(
                        has_bpe_model
                            && !self.corpus_training_running
                            && !self.token_projection_benchmark_running
                            && !self.token_projection_cache_budget_benchmark_running
                            && !self.incremental_generation_benchmark_running
                            && !self.supervised_generation_evaluation_running,
                        egui::Button::new("Benchmark full vs incremental generation"),
                    )
                    .on_hover_text(
                        "Works with dense or compact projections. Fixed synthetic token prefixes; requires context length > 1 and an adapter-free all-tanh-RNN stack. This is a local diagnostic, not generation-quality or target-device evidence.",
                    )
                    .clicked()
                {
                    self.spawn_incremental_generation_benchmark();
                }
                if self.corpus_training_running
                    && self.corpus_training_is_tokenized
                    && !self.corpus_training_is_supervised
                {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    let button_text = if cancellation_requested {
                        "Cancellation requested…"
                    } else {
                        "Cancel after current epoch"
                    };
                    if ui
                        .add_enabled(!cancellation_requested, egui::Button::new(button_text))
                        .clicked()
                    {
                        self.request_corpus_training_cancel();
                    }
                }
            });
            ui.small("Dense projections remain the default. The opt-in mode reconstructs fixed base matrices from layer-local PRNG seeds and trains low-rank residuals; at low ranks it can trade extra compute for a smaller raw projection payload, while high ranks may erase the savings. Continuation preserves the checkpoint's mode. Payload estimates exclude runtime, allocator, activations, and OS memory and do not imply a quality gain.");
            if has_bpe_model {
                ui.small("Continuation uses the active checkpoint's existing BPE vocabulary, merges, seed, and token context. The controls above apply only to a new model.");
            } else {
                ui.small("Load or train a BPE checkpoint to enable token-level continuation. The character-level trainer above remains a separate path.");
            }
            ui.small(&self.token_training_status);
            ui.small(&self.token_projection_benchmark_status);
            if let Some(benchmark) = &self.token_projection_benchmark_report {
                ui.monospace(format!(
                    "Captured snapshot · {} contexts × {} iterations · compact {:.2} ms ({:.1} contexts/s) · dense {:.2} ms ({:.1} contexts/s) · max base probability difference {:.3e}",
                    benchmark.contexts,
                    benchmark.iterations,
                    benchmark.compact_elapsed_milliseconds,
                    benchmark.compact_contexts_per_second,
                    benchmark.dense_elapsed_milliseconds,
                    benchmark.dense_contexts_per_second,
                    benchmark.maximum_base_probability_difference
                ));
                if benchmark.compact_projection_cache_reused_across_contexts {
                    ui.small(format!(
                        "Compact generation session cache: {} B of dense f32 projections, built in {:.3} ms (outside timed batches) and reused across generated tokens. Excluded from raw checkpoint-payload estimates.",
                        benchmark.compact_transient_projection_cache_f32_bytes,
                        benchmark.compact_projection_cache_build_milliseconds
                    ));
                } else {
                    ui.small(format!(
                        "Compact per-context projection cache: {} B of dense f32 matrices; TTT adaptation prevents reuse across generated tokens. Excluded from raw checkpoint-payload estimates.",
                        benchmark.compact_transient_projection_cache_f32_bytes
                    ));
                }
                ui.small("CPU microbenchmark on fixed synthetic token contexts, including bounded prompt adaptation; this is not held-out quality or a target-device speed claim. Compact and dense modes may adapt differently.");
                if let Some(regeneration) = &benchmark.on_demand_projection_reconstruction {
                    ui.small(format!(
                        "On-demand PRNG projection reconstruction benchmark · {} contexts × {} iterations · {:.1} contexts/s ({:.2} ms) · projection cache {} B f32 · recurrent-state payload {} B f32 · max probability Δ {:.2e}. Reconstructs each seeded base-plus-residual scalar during its multiply, trading repeated compute for no dense projection cache. Payload estimates are not peak RAM.",
                        regeneration.contexts,
                        regeneration.iterations,
                        regeneration.contexts_per_second,
                        regeneration.elapsed_milliseconds,
                        regeneration.transient_projection_cache_f32_bytes,
                        regeneration.recurrent_state_f32_bytes,
                        regeneration.maximum_probability_difference
                    ));
                }
                if let Some(incremental) = &benchmark.incremental_generation {
                    ui.small(format!(
                        "Incremental tanh-RNN stack generation · {} prefixes × {} tokens × {} passes · cached full recompute {:.1} tokens/s ({:.2} ms) vs recurrent-state reuse {:.1} tokens/s ({:.2} ms) · state {} B f32 + projection cache {} B f32 (built {:.3} ms outside timed batches) · max probability Δ {:.2e}. Synthetic prefix growth only, before context sliding; local microbenchmark, not capability evidence.",
                        incremental.contexts,
                        incremental.generated_tokens_per_context,
                        incremental.iterations,
                        incremental.full_recompute_tokens_per_second,
                        incremental.full_recompute_elapsed_milliseconds,
                        incremental.incremental_tokens_per_second,
                        incremental.incremental_elapsed_milliseconds,
                        incremental.state_f32_bytes,
                        incremental.projection_cache_f32_bytes,
                        incremental.projection_cache_build_milliseconds,
                        incremental.maximum_probability_difference
                    ));
                } else {
                    ui.small("Incremental-generation benchmark is not applicable: it requires context length > 1 and an all-tanh-RNN stack without adapters or TTT.");
                }
            }
            ui.small(&self.token_projection_cache_budget_benchmark_status);
            if let Some(benchmark) = &self.token_projection_cache_budget_benchmark_report {
                let strategy = match benchmark.strategy {
                    training::TanhRnnProjectionGenerationStrategy::Cached => "full cache",
                    training::TanhRnnProjectionGenerationStrategy::PartiallyCached => {
                        "partial cache"
                    }
                    training::TanhRnnProjectionGenerationStrategy::OnDemand => "on-demand",
                };
                ui.small(format!(
                    "Cache-budget comparison · {strategy} · {} contexts × {} passes · {} B budget / {} B full estimate / {} B selected · cached layers {:?} · budget plan/materialization {:.3}/{:.3} ms · full-reference materialization {:.3} ms · fixed-context full/budget {:.1}/{:.1} contexts/s ({:.2}/{:.2} ms) · max probability Δ {:.2e} · estimated work not regenerated {}/{} units per step. Selected payload excludes the full-cache reference and is not peak RAM.",
                    benchmark.contexts,
                    benchmark.iterations,
                    benchmark.projection_cache_budget_bytes,
                    benchmark.estimated_full_projection_cache_f32_bytes,
                    benchmark.selected_projection_cache_f32_bytes,
                    benchmark.cached_projection_layer_indices,
                    benchmark.budget_plan_milliseconds,
                    benchmark.budgeted_cache_build_milliseconds,
                    benchmark.full_cache_build_milliseconds,
                    benchmark.full_cache_contexts_per_second,
                    benchmark.budgeted_contexts_per_second,
                    benchmark.full_cache_elapsed_milliseconds,
                    benchmark.budgeted_elapsed_milliseconds,
                    benchmark.maximum_probability_difference,
                    benchmark.estimated_projection_reconstruction_work_units_avoided_per_step,
                    benchmark.estimated_projection_reconstruction_work_units_per_step
                ));
                if let Some(contexts) = benchmark.full_cache_build_break_even_contexts {
                    ui.small(format!(
                        "Measured setup crossover · full-cache construction repays its extra cost over budget planning plus selected-cache construction after about {contexts:.1} fixed contexts. This is a local diagnostic, not a generated-token forecast."
                    ));
                }
            }
            if let Some(sweep) = &self.token_projection_cache_budget_sweep_report {
                ui.small(format!(
                    "Five-point cache-budget sweep · {} passes per point; timings are local CPU diagnostics.",
                    sweep.iterations
                ));
                for point in &sweep.points {
                    let benchmark = &point.benchmark;
                    let strategy = match benchmark.strategy {
                        training::TanhRnnProjectionGenerationStrategy::Cached => "full cache",
                        training::TanhRnnProjectionGenerationStrategy::PartiallyCached => {
                            "partial cache"
                        }
                        training::TanhRnnProjectionGenerationStrategy::OnDemand => "on-demand",
                    };
                    ui.monospace(format!(
                        "{:>3}% · {strategy} · budget/selected/full {} / {} / {} B · layers {:?} · plan/selected-build/full-reference-build {:.3}/{:.3}/{:.3} ms · {:.1} budgeted contexts/s · max probability Δ {:.2e}",
                        point.budget_percent,
                        benchmark.projection_cache_budget_bytes,
                        benchmark.selected_projection_cache_f32_bytes,
                        benchmark.estimated_full_projection_cache_f32_bytes,
                        benchmark.cached_projection_layer_indices,
                        benchmark.budget_plan_milliseconds,
                        benchmark.budgeted_cache_build_milliseconds,
                        benchmark.full_cache_build_milliseconds,
                        benchmark.budgeted_contexts_per_second,
                        benchmark.maximum_probability_difference
                    ));
                    if let Some(contexts) = benchmark.full_cache_build_break_even_contexts {
                        ui.small(format!(
                            "Full-cache setup payback estimate: about {contexts:.1} fixed contexts; budget planning and selected-cache construction are included."
                        ));
                    }
                }
                ui.small("Whole-layer selection may leave budget unused; payload excludes runtime memory and the full-cache reference. This is not peak RAM or target-device evidence.");
            }
            ui.small(&self.incremental_generation_benchmark_status);
            if let Some(benchmark) = &self.incremental_generation_benchmark_report {
                ui.small(format!(
                    "Standalone incremental-generation microbenchmark · {} prefixes × {} tokens × {} passes · cached full recompute {:.1} tokens/s ({:.2} ms) vs recurrent-state reuse {:.1} tokens/s ({:.2} ms) · recurrent state {} B f32 + projection cache {} B f32 (build {:.3} ms outside timed batches) · max probability Δ {:.2e}. Fixed synthetic traces stop before context sliding; local diagnostic only.",
                    benchmark.contexts,
                    benchmark.generated_tokens_per_context,
                    benchmark.iterations,
                    benchmark.full_recompute_tokens_per_second,
                    benchmark.full_recompute_elapsed_milliseconds,
                    benchmark.incremental_tokens_per_second,
                    benchmark.incremental_elapsed_milliseconds,
                    benchmark.state_f32_bytes,
                    benchmark.projection_cache_f32_bytes,
                    benchmark.projection_cache_build_milliseconds,
                    benchmark.maximum_probability_difference
                ));
            }
            if let Some(progress) = &self.token_training_progress {
                ui.add(egui::ProgressBar::new(progress.epoch as f32 / progress.epochs as f32).show_percentage());
            }
            if let Some(report) = &self.token_training_report {
                ui.separator();
                ui.small("Last BPE training/continuation report; the active checkpoint may have changed since this run.");
                ui.monospace(format!(
                    "{} epochs · train loss {:.3} → {:.3} · validation loss {:.3} → {:.3} / {:.1}% next-token accuracy · final test loss {:.3} / {:.1}% next-token accuracy",
                    report.epochs_completed,
                    report.initial_train_loss,
                    report.final_train_loss,
                    report.initial_validation_loss,
                    report.final_validation_loss,
                    report.final_validation_accuracy_percent,
                    report.final_test_loss,
                    report.final_test_accuracy_percent
                ));
                ui.monospace(format!(
                    "{} / {} / {} train/validation/test tokens · {} / {} / {} next-token examples · vocab {} · context {} tokens · {} learned scalars ({} f32 bytes)",
                    report.training_tokens,
                    report.validation_tokens,
                    report.test_tokens,
                    report.training_examples,
                    report.validation_examples,
                    report.test_examples,
                    report.model.vocabulary.len(),
                    report.model.context_length,
                    report.model.parameter_count(),
                    report.model.parameter_count() * std::mem::size_of::<f32>()
                ));
                let storage = report.model.seed_weight_storage_profile();
                if storage.generated_tanh_rnn_projection_weights > 0 {
                    ui.small(format!(
                        "PRNG projection storage: {} base tanh-RNN weights regenerated from {} B of seeds + {} B learned low-rank residuals = {} B raw payload, versus {} B dense f32; each compact sequence forward temporarily caches that dense-equivalent payload. Exclude checkpoint metadata/runtime and do not infer quality from bytes.",
                        storage.generated_tanh_rnn_projection_weights,
                        storage.tanh_rnn_projection_seed_bytes,
                        storage.tanh_rnn_projection_residual_f32_bytes,
                        storage.tanh_rnn_projection_compact_payload_bytes,
                        storage.tanh_rnn_projection_dense_f32_equivalent_bytes
                    ));
                } else {
                    ui.small("Dense tanh-RNN projection storage is active; no base matrices are regenerated from layer-local seeds.");
                }
                let tokenizer_status = if report.continued_from_existing_model {
                    "Existing tokenizer reused; no tokenizer-training text was consumed.".to_string()
                } else {
                    format!(
                        "Tokenizer fitted on {} training-prefix characters.",
                        report.tokenizer_training_characters
                    )
                };
                ui.small(format!(
                    "{tokenizer_status} Source snapshot {} bytes from {} file(s){}.",
                    report.source_bytes_read,
                    report.source_files_read,
                    if report.source_truncated { " (bounded source was truncated)" } else { "" }
                ));
                if let Some(last) = report.history.last() {
                    ui.small(format!(
                        "Measured CPU throughput proxy: {:.1} next-token examples/s after {:.2}s. Test metrics are corpus-specific; no held-out coding/chat capability benchmark has been run.",
                        last.training_examples_per_second,
                        last.elapsed_seconds
                    ));
                }
            }
        });
        ui.add_space(8.0);
        #[cfg(not(target_os = "android"))]
        let mut choose_supervised_dataset = false;
        ui.group(|ui| {
            ui.heading("Supervised JSONL training · assistant-response-only loss");
            ui.label("Train the same standalone BPE model on bounded supervised records. Accepted JSONL lines are either prompt/response objects or conversations with system/user/assistant role messages. Non-assistant messages provide context; only assistant response tokens are targets. The tokenizer is fitted on the chronological training conversations only.");
            ui.small("Safety and split rules: regular UTF-8 JSONL file, at most 1 MiB and 512 conversations, at least 10 conversations for chronological 70/15/15 conversation-level train/validation/test splits, at most 32 messages per conversation, and exact prompt duplicates rejected. Assistant-role prompts use `system:`, `user:`, and `assistant:` text prefixes; prompt/response records use the supplied prompt verbatim.");
            ui.small("Fresh JSONL training uses the optional seeded tanh-RNN projection setting in the BPE panel above; dense remains the default. Supervised continuation retains the checkpoint's existing representation.");
            let has_bpe_model = self
                .trained_model
                .as_ref()
                .is_some_and(|model| model.tokenizer.is_some());
            let can_train = !self.corpus_training_running
                && !self.token_projection_benchmark_running
                && !self.token_projection_cache_budget_benchmark_running
                && !self.incremental_generation_benchmark_running
                && !self.supervised_generation_evaluation_running
                && !self.supervised_jsonl_path.trim().is_empty();
            let can_evaluate_generation = !self.corpus_training_running
                && !self.token_projection_benchmark_running
                && !self.token_projection_cache_budget_benchmark_running
                && !self.incremental_generation_benchmark_running
                && !self.supervised_generation_evaluation_running
                && has_bpe_model
                && !self.supervised_jsonl_path.trim().is_empty();
            let can_continue = can_train && has_bpe_model;
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled(
                    !self.corpus_training_running,
                    egui::TextEdit::singleline(&mut self.supervised_jsonl_path)
                        .hint_text("/path/to/conversations.jsonl")
                        .desired_width(430.0),
                );
                #[cfg(not(target_os = "android"))]
                if ui
                    .add_enabled(
                        !self.corpus_training_running,
                        egui::Button::new("Choose JSONL…"),
                    )
                    .clicked()
                {
                    choose_supervised_dataset = true;
                }
                #[cfg(target_os = "android")]
                if ui
                    .add_enabled(
                        !self.corpus_training_running && !self.android_picker_running,
                        egui::Button::new("Choose JSONL…"),
                    )
                    .clicked()
                {
                    self.choose_supervised_jsonl();
                }
                if ui
                    .add_enabled(can_train, egui::Button::new("Train supervised BPE from scratch"))
                    .clicked()
                {
                    self.spawn_supervised_token_corpus_training();
                }
                if ui
                    .add_enabled(can_continue, egui::Button::new("Continue BPE with response-only loss"))
                    .clicked()
                {
                    self.spawn_supervised_token_corpus_continuation();
                }
                let evaluation_button_label = if self.supervised_generation_evaluation_running {
                    "Generating test-tail responses…"
                } else {
                    "Free-generate on JSONL test tail"
                };
                if ui
                    .add_enabled(
                        can_evaluate_generation,
                        egui::Button::new(evaluation_button_label),
                    )
                    .clicked()
                {
                    self.spawn_supervised_generation_evaluation();
                }
                if self.corpus_training_running && self.corpus_training_is_supervised {
                    let cancellation_requested = self
                        .corpus_training_cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    let button_text = if cancellation_requested {
                        "Cancellation requested…"
                    } else {
                        "Cancel after current epoch"
                    };
                    if ui
                        .add_enabled(!cancellation_requested, egui::Button::new(button_text))
                        .clicked()
                    {
                        self.request_corpus_training_cancel();
                    }
                }
            });
            if !has_bpe_model {
                ui.small("From-scratch training is available now. Supervised continuation enables only after loading or training a BPE checkpoint; character checkpoints are not silently converted.");
            } else {
                ui.small("Continuation retains the loaded checkpoint's BPE tokenizer, token context, seed, and recurrent weights; only assistant-response examples update weights.");
            }
            ui.small(&self.supervised_training_status);
            ui.small("Free-generation evaluation scores only the selected JSONL's final chronological test tail (up to 32 evenly spaced turns) and requires an active BPE model. Verify that the tail was not used by earlier training or continuation; checkpoint provenance is not tracked. Compact non-TTT evaluation reuses one transient projection cache across responses to avoid repeated reconstruction; this is compute amortization, not a peak-memory or speed claim.");
            ui.small(&self.supervised_generation_evaluation_status);
            if let Some(progress) = &self.supervised_training_progress {
                ui.add(egui::ProgressBar::new(progress.epoch as f32 / progress.epochs as f32).show_percentage());
            }
            if let Some(report) = &self.supervised_training_report {
                ui.separator();
                ui.small("Last supervised run; the active checkpoint may have changed since these metrics were recorded.");
                ui.monospace(format!(
                    "{} epochs · response loss {:.3} → {:.3} · validation response loss {:.3} → {:.3} / {:.1}% next-response-token accuracy · final test response loss {:.3} / {:.1}% accuracy",
                    report.epochs_completed,
                    report.initial_train_loss,
                    report.final_train_loss,
                    report.initial_validation_loss,
                    report.final_validation_loss,
                    report.final_validation_accuracy_percent,
                    report.final_test_loss,
                    report.final_test_accuracy_percent
                ));
                ui.monospace(format!(
                    "Conversations train/validation/test: {} / {} / {} · assistant turns: {} / {} / {} · response tokens: {} / {} / {} · sampled targets: {} / {} / {}",
                    report.training_conversations,
                    report.validation_conversations,
                    report.test_conversations,
                    report.training_assistant_turns,
                    report.validation_assistant_turns,
                    report.test_assistant_turns,
                    report.training_response_tokens,
                    report.validation_response_tokens,
                    report.test_response_tokens,
                    report.training_examples,
                    report.validation_examples,
                    report.test_examples
                ));
                let storage = report.model.seed_weight_storage_profile();
                if storage.generated_tanh_rnn_projection_weights > 0 {
                    ui.small(format!(
                        "PRNG projection storage: {} base tanh-RNN weights regenerated from {} B of seeds + {} B learned low-rank residuals = {} B raw payload, versus {} B dense f32; each compact sequence forward temporarily caches that dense-equivalent payload. Exclude checkpoint metadata/runtime and do not infer quality from bytes.",
                        storage.generated_tanh_rnn_projection_weights,
                        storage.tanh_rnn_projection_seed_bytes,
                        storage.tanh_rnn_projection_residual_f32_bytes,
                        storage.tanh_rnn_projection_compact_payload_bytes,
                        storage.tanh_rnn_projection_dense_f32_equivalent_bytes
                    ));
                } else {
                    ui.small("Dense tanh-RNN projection storage is active; no base matrices are regenerated from layer-local seeds.");
                }
                ui.small(format!(
                    "Vocab {} · context {} tokens · tokenizer-fit prefix {} scalars · source {} bytes · {} learned scalars. These metrics are next-token measurements on the supplied data, not evidence of held-out instruction following or coding ability.",
                    report.model.vocabulary.len(),
                    report.model.context_length,
                    report.tokenizer_training_characters,
                    report.source_bytes_read,
                    report.model.parameter_count()
                ));
                if let Some(last) = report.history.last() {
                    ui.small(format!(
                        "Measured CPU throughput proxy: {:.1} assistant-response target examples/s after {:.2}s.",
                        last.training_examples_per_second,
                        last.elapsed_seconds
                    ));
                }
            }
            if let Some(evaluation) = &self.supervised_generation_evaluation_report {
                ui.separator();
                ui.monospace(format!(
                    "Free-generation on {} · snapshot seed {:016x} · {} test conversations · {} available / {} evaluated turns{} · trimmed exact match {} / {} ({:.1}%) · mean whitespace-token F1 {:.1}%",
                    evaluation.source_label,
                    evaluation.model_seed,
                    evaluation.test_conversations,
                    evaluation.available_test_assistant_turns,
                    evaluation.evaluated_assistant_turns,
                    if evaluation.sampled_test_turns { " (evenly sampled)" } else { "" },
                    evaluation.trimmed_exact_matches,
                    evaluation.evaluated_assistant_turns,
                    evaluation.trimmed_exact_match_percent,
                    evaluation.mean_whitespace_token_f1_percent
                ));
                ui.small(format!(
                    "Deterministic decode settings: {} character cap, temperature {:.2}, sampling seed {:016x}. Whitespace-token F1 is a case-sensitive lexical-overlap proxy; inspect outputs and do not treat it as semantic quality.",
                    evaluation.max_new_characters,
                    evaluation.temperature,
                    evaluation.sampling_seed
                ));
                for case in evaluation.cases.iter().take(4) {
                    ui.collapsing(
                        format!(
                            "Record {} turn {} · exact {} · whitespace-token F1 {:.1}%",
                            case.conversation_index,
                            case.assistant_turn_index,
                            case.trimmed_exact_match,
                            case.whitespace_token_f1_percent
                        ),
                        |ui| {
                            ui.label("Prompt");
                            ui.monospace(case.prompt.as_str());
                            ui.label("Reference response");
                            ui.monospace(case.reference_response.as_str());
                            ui.label("Generated response");
                            ui.monospace(case.generated_response.as_str());
                        },
                    );
                }
            }
        });
        #[cfg(not(target_os = "android"))]
        if choose_supervised_dataset {
            self.choose_supervised_jsonl();
        }
        ui.add_space(8.0);
        let has_recurrent_model = self
            .trained_model
            .as_ref()
            .is_some_and(|model| model.recurrent.is_some() && model.tokenizer.is_none());
        let can_edit_dataset =
            !self.corpus_training_running && !self.paired_media_entry_validation_running;
        let can_train_editor_dataset = can_edit_dataset
            && has_recurrent_model
            && !self.paired_media_dataset.is_empty()
            && !self.paired_media_dataset_root.trim().is_empty();
        let can_train_legacy_manifest = !self.corpus_training_running
            && has_recurrent_model
            && !self.paired_media_manifest_path.trim().is_empty();
        let mut choose_dataset_root = false;
        let mut choose_media_to_add = false;
        let mut open_manifest = false;
        let mut save_manifest = false;
        let mut train_editor_dataset = false;
        let mut train_legacy_manifest = false;
        let mut remove_pair = None;
        let mut move_pair = None;
        let mut add_media_part = None;
        let mut remove_media_part = None;
        let mut move_media_part = None;
        ui.group(|ui| {
            ui.heading("Paired media + text training · in-app dataset editor");
            ui.label("Create each bounded example from an ordered combination of up to 8 local image, audio, and/or video files, plus prompt and target text. Fixed seed-derived frontends feed identity-start affine maps; paired BPTT and TTT update every modality present in the shared stream, while inactive maps stay unchanged.");
            ui.horizontal_wrapped(|ui| {
                ui.label("Dataset folder");
                ui.add_enabled(
                    can_edit_dataset,
                    egui::TextEdit::singleline(&mut self.paired_media_dataset_root)
                        .hint_text("Choose the folder containing your media files")
                        .desired_width(440.0),
                );
                if ui
                    .add_enabled(can_edit_dataset, egui::Button::new("Browse folder…"))
                    .clicked()
                {
                    choose_dataset_root = true;
                }
            });
            ui.small("Media files stay where they are. Every part must resolve to a regular file inside the dataset folder; symlinks that escape it are rejected. The order shown below defines the stream order; frame/audio timestamps remain source-local metadata.");
            ui.horizontal_wrapped(|ui| {
                ui.label("Prompt");
                ui.add_enabled(
                    can_edit_dataset,
                    egui::TextEdit::singleline(&mut self.paired_media_prompt)
                        .hint_text("Optional context, up to 1,024 characters")
                        .desired_width(430.0),
                );
            });
            ui.label("Target text (required; up to 4,096 characters)");
            ui.add_enabled(
                can_edit_dataset,
                egui::TextEdit::multiline(&mut self.paired_media_target)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("What text should be paired with this media?"),
            );
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        can_edit_dataset && !self.paired_media_dataset_root.trim().is_empty(),
                        egui::Button::new("Select one or more media files and add example…"),
                    )
                    .clicked()
                {
                    choose_media_to_add = true;
                }
                if ui
                    .add_enabled(can_edit_dataset, egui::Button::new("Open manifest…"))
                    .clicked()
                {
                    open_manifest = true;
                }
                if ui
                    .add_enabled(
                        can_edit_dataset && !self.paired_media_dataset.is_empty(),
                        egui::Button::new("Save manifest…"),
                    )
                    .clicked()
                {
                    save_manifest = true;
                }
            });
            ui.label(format!(
                "Dataset · {} / 32 pairs · {} / 8,192 target characters",
                self.paired_media_dataset.len(),
                self.paired_media_dataset
                    .iter()
                    .map(|entry| entry.target.chars().flat_map(char::to_lowercase).count())
                    .sum::<usize>()
            ));
            egui::ScrollArea::vertical()
                .max_height(190.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    if self.paired_media_dataset.is_empty() {
                        ui.small("No examples yet. Choose a dataset folder, enter prompt/target text, then select one or more media files.");
                    }
                    for (index, entry) in self.paired_media_dataset.iter().enumerate() {
                        ui.group(|ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.strong(format!("{}.", index + 1));
                                ui.label(format!("{} ordered media part(s)", entry.media_paths.len()));
                                if ui
                                    .add_enabled(
                                        can_edit_dataset
                                            && entry.media_paths.len()
                                                < training::MAX_MEDIA_PARTS_PER_EXAMPLE,
                                        egui::Button::new("Add media part…"),
                                    )
                                    .clicked()
                                {
                                    add_media_part = Some(index);
                                }
                                if ui
                                    .add_enabled(can_edit_dataset && index > 0, egui::Button::new("↑"))
                                    .on_hover_text("Move pair up")
                                    .clicked()
                                {
                                    move_pair = Some((index, -1));
                                }
                                if ui
                                    .add_enabled(
                                        can_edit_dataset && index + 1 < self.paired_media_dataset.len(),
                                        egui::Button::new("↓"),
                                    )
                                    .on_hover_text("Move pair down")
                                    .clicked()
                                {
                                    move_pair = Some((index, 1));
                                }
                                if ui
                                    .add_enabled(can_edit_dataset, egui::Button::new("Remove"))
                                    .clicked()
                                {
                                    remove_pair = Some(index);
                                }
                            });
                            for (part_index, path) in entry.media_paths.iter().enumerate() {
                                ui.push_id(("paired-media-part", index, part_index), |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.small(format!(
                                            "Part {} · {}",
                                            part_index + 1,
                                            path.file_name()
                                                .and_then(|name| name.to_str())
                                                .unwrap_or("local media file")
                                        ));
                                        if ui
                                            .add_enabled(
                                                can_edit_dataset && part_index > 0,
                                                egui::Button::new("↑"),
                                            )
                                            .on_hover_text("Move this media part earlier")
                                            .clicked()
                                        {
                                            move_media_part = Some((index, part_index, -1));
                                        }
                                        if ui
                                            .add_enabled(
                                                can_edit_dataset
                                                    && part_index + 1 < entry.media_paths.len(),
                                                egui::Button::new("↓"),
                                            )
                                            .on_hover_text("Move this media part later")
                                            .clicked()
                                        {
                                            move_media_part = Some((index, part_index, 1));
                                        }
                                        if ui
                                            .add_enabled(
                                                can_edit_dataset && entry.media_paths.len() > 1,
                                                egui::Button::new("Remove part"),
                                            )
                                            .clicked()
                                        {
                                            remove_media_part = Some((index, part_index));
                                        }
                                    });
                                });
                            }
                            ui.small(format!("Prompt: {}", entry.prompt));
                            ui.small(format!("Target: {}", entry.target));
                        });
                    }
                });
            if self.paired_media_entry_validation_running {
                ui.label("Validating the selected media with the bounded local decoder…");
            }
            ui.small(&self.paired_media_dataset_status);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        can_train_editor_dataset,
                        egui::Button::new("Train edited dataset on recurrent model"),
                    )
                    .clicked()
                {
                    train_editor_dataset = true;
                }
            });
            ui.separator();
            ui.label("Compatibility · existing JSONL manifest path");
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled(
                    !self.corpus_training_running,
                    egui::TextEdit::singleline(&mut self.paired_media_manifest_path)
                        .hint_text("/path/to/pairs.jsonl")
                        .desired_width(440.0),
                );
                if ui
                    .add_enabled(
                        can_train_legacy_manifest,
                        egui::Button::new("Train directly from manifest path"),
                    )
                    .clicked()
                {
                    train_legacy_manifest = true;
                }
            });
            ui.small("The JSONL writer stores ordered relative paths in `media_parts`; legacy single-path `media` rows still load. Limits remain 1 MiB, 32 examples, 8 parts per example, 1,024 prompt characters, 4,096 target characters per example, 8,192 total target characters, and 1,024 projected tokens per combined stream. Strict image/audio/video decoder, duration, file-size, and timeout bounds remain in force; audio/video require FFmpeg and FFprobe.");
            if !has_recurrent_model {
                ui.small("Load or train a character-level recurrent checkpoint first. BPE token checkpoints are not compatible with this character-target paired-media trainer; neither editor nor manifest training falls back to text-only examples.");
            }
            ui.label(&self.paired_media_training_status);
            if let Some(report) = &self.paired_media_training_report {
                ui.small(format!(
                    "Last run · {} pair(s) · {} target characters · {} completed epoch(s) · paired loss {:.3} → {:.3} · fixed projection parameters: none (existing checkpoint schema remains unchanged).",
                    report.pairs,
                    report.target_characters,
                    report.epochs_completed,
                    report.initial_loss,
                    report.final_loss
                ));
            }
            ui.small("Media participates in the supervised recurrent update, but the projector is a tiny fixed random-feature map and the character-level model has very limited capacity. Treat this as tested training mechanics—not OCR, transcription, captioning, or demonstrated semantic understanding.");
        });
        if choose_dataset_root {
            self.choose_paired_media_dataset_root();
        }
        if choose_media_to_add {
            self.choose_and_add_paired_media();
        }
        if let Some(index) = add_media_part {
            self.choose_and_add_paired_media_part(index);
        }
        if open_manifest {
            self.choose_and_load_paired_media_manifest();
        }
        if save_manifest {
            self.choose_and_save_paired_media_manifest();
        }
        if let Some(index) = remove_pair {
            self.remove_paired_media_entry(index);
        }
        if let Some((index, offset)) = move_pair {
            self.move_paired_media_entry(index, offset);
        }
        if let Some((pair_index, part_index)) = remove_media_part {
            self.remove_paired_media_part(pair_index, part_index);
        }
        if let Some((pair_index, part_index, offset)) = move_media_part {
            self.move_paired_media_part(pair_index, part_index, offset);
        }
        if train_editor_dataset {
            self.spawn_paired_media_dataset_training();
        }
        if train_legacy_manifest {
            self.spawn_paired_media_training();
        }
        ui.add_space(8.0);
        let has_tanh_rnn =
            self.architecture_draft
                .runnable_architecture()
                .is_some_and(|architecture| {
                    architecture
                        .mixer_kinds
                        .contains(&architecture::RunnableMixerKind::TanhRnn)
                });
        if !has_tanh_rnn {
            self.two_phase_seeded_rnn_projection_enabled = false;
        }
        let mut adopt_two_phase_candidate = false;
        ui.group(|ui| {
            ui.heading("Two-phase recurrent pretraining · 70/15/15 warmup + optional seed evolution");
            ui.label("Phase 1 trains the selected character embedding, readout, and 1–8 ordered tanh-RNN, project-defined State Matrix, LIV-convolution, TTT-E2E Hidden State, projected Gated DeltaNet, and/or ROSA blocks at one shared hidden width with manual CPU gradients over bounded character windows. Supported legacy seeded, MoSLoRA, and SuLoRA adapters follow in the order shown in the Architecture Designer. A fresh GUI session selects project-defined State Matrix → LIV → TTT-E2E Hidden State → ROSA → Gated DeltaNet, then SuLoRA. The sequence-local Hidden State recurrence is distinct from the bounded procedural support/query TTT adaptation method, which also runs in staged recurrent training; the support/query trace includes ROSA's learned embeddings while treating hard routes as locally constant. This is a bounded cooperating subset, not canonical/full Chimera. Training uses 70% of one bounded corpus snapshot, 15% for candidate selection, and an independent final 15% for scoring. Optional phase 2 mutates the procedural readout seed and continues the learned model tensors at their existing shapes.");
            ui.colored_label(
                egui::Color32::from_rgb(244, 190, 90),
                "This is a CPU-only procedural training path; selecting the Chimera preset does not start training automatically. Schema v26 stores ordered ROSA recurrence tensors independently from the legacy ROSA adapter; v1–v25 retain historical loading semantics. Reset to runnable preset still selects the legacy tanh-RNN design. All recurrence blocks and adapters are bounded/noncanonical variants; the sequence-local Hidden State recurrence and support/query TTT procedure are distinct. No GPU inference/training or coordinated streaming-generation path is included.",
            );
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled_ui(!self.corpus_training_running, |ui| {
                    ui.checkbox(&mut self.two_phase_evolve_seed, "Run optional procedural seed evolution after warmup");
                    if self.two_phase_evolve_seed {
                        ui.add(egui::Slider::new(&mut self.two_phase_evolution_candidates, 1..=8).text("candidate seeds"));
                        ui.add(egui::Slider::new(&mut self.two_phase_evolution_epochs, 1..=4).text("epochs / candidate"));
                    }
                });
                ui.add_enabled_ui(!self.corpus_training_running && has_tanh_rnn, |ui| {
                    ui.checkbox(
                        &mut self.two_phase_seeded_rnn_projection_enabled,
                        "Regenerate tanh-RNN projection bases from seeds",
                    );
                    if self.two_phase_seeded_rnn_projection_enabled {
                        ui.add(
                            egui::Slider::new(
                                &mut self.two_phase_seeded_rnn_residual_rank,
                                1..=4,
                            )
                            .text("trainable residual rank"),
                        );
                    }
                });
                if ui
                    .add_enabled(
                        !self.corpus_training_running
                            && !self.token_projection_benchmark_running
                            && !self.token_projection_cache_budget_benchmark_running
                            && !self.incremental_generation_benchmark_running
                            && !self.corpus_path.trim().is_empty()
                            && self.architecture_draft.runnable_shape().is_some(),
                        egui::Button::new("Run staged 70/15/15 training"),
                    )
                    .clicked()
                {
                    self.spawn_two_phase_training();
                }
            });
            ui.small("Experimental storage option: only tanh-RNN input/recurrent bases are regenerated from a layer seed; a trainable low-rank residual remains explicit. Dense tanh-RNN weights stay the default, and every other Chimera recurrence layer/adapter is unchanged. Choose a tanh-RNN block in the Architecture Designer to enable it; narrow matrices or larger residual ranks can erase the storage savings. Opting in also trains a same-seed, same-split dense control for a held-out comparison, so warmup work is approximately doubled.");
            ui.small("The runnable design limits are embedding 1–8, hidden width 1–16, and readout rank 1–8. Cancellation uses the same flag across warmup, the optional dense control, and every candidate boundary. The selected compact or dense warmup becomes the active model on completion; the comparison control is never installed, and an evolved model is never installed automatically. Final-test scores are reported after selection and never guide candidate choice.");
            if let Some(report) = &self.two_phase_report {
                ui.separator();
                ui.monospace(format!(
                    "Warmup · {} epoch(s) · {} train / {} selection-validation examples · final test {} examples: seed {:016x}, loss {:.3}, accuracy {:.1}%",
                    report.warmup.epochs_completed,
                    report.warmup.training_examples,
                    report.warmup.validation_examples,
                    report.independent_test_examples,
                    report.warmup_test.seed,
                    report.warmup_test.loss,
                    report.warmup_test.accuracy_percent
                ));
                if let Some(control) = &report.dense_tanh_rnn_projection_control {
                    let compact_payload = report
                        .warmup
                        .model
                        .seed_weight_storage_profile()
                        .raw_stored_model_payload_bytes();
                    let dense_payload = control.storage.raw_stored_model_payload_bytes();
                    ui.small(format!(
                        "Matched dense control · same seed, corpus snapshot, split, and requested settings · compact/dense completed epochs {}/{} · {} final-test examples · selection-validation loss compact/dense {:.3}/{:.3}, accuracy {:.1}%/{:.1}% · final-test loss {:.3}/{:.3} (Δ {:+.3}), accuracy {:.1}%/{:.1}% · raw stored payload {compact_payload}/{dense_payload} B (compact saves {} B){}.",
                        report.warmup.epochs_completed,
                        control.epochs_completed,
                        control.independent_test_examples,
                        report.warmup.final_validation_loss,
                        control.final_validation_loss,
                        report.warmup.final_validation_accuracy_percent,
                        control.final_validation_accuracy_percent,
                        report.warmup_test.loss,
                        control.test.loss,
                        control.test.loss - report.warmup_test.loss,
                        report.warmup_test.accuracy_percent,
                        control.test.accuracy_percent,
                        dense_payload.saturating_sub(compact_payload),
                        if control.cancelled {
                            format!(" · dense control cancelled after {} complete epoch(s)", control.epochs_completed)
                        } else {
                            format!(" · dense control completed {} epoch(s)", control.epochs_completed)
                        }
                    ));
                } else if report.tanh_rnn_projection_benchmark.is_some() {
                    ui.small("Dense-control quality run was skipped because compact warmup was cancelled before it could start.");
                }
                if let Some(benchmark) = &report.tanh_rnn_projection_benchmark {
                    let cache_note = if benchmark.compact_projection_cache_reused_across_contexts {
                        format!(
                            "reusable compact cache {} B f32 (built in {:.3} ms)",
                            benchmark.compact_transient_projection_cache_f32_bytes,
                            benchmark.compact_projection_cache_build_milliseconds
                        )
                    } else {
                        format!(
                            "per-context compact cache {} B f32 (TTT; not shared)",
                            benchmark.compact_transient_projection_cache_f32_bytes
                        )
                    };
                    ui.small(format!(
                        "Seeded tanh-RNN inference microbenchmark · {} fixed vocab-derived contexts × {} passes · cached compact {:.1} contexts/s ({:.2} ms) vs persistent dense {:.1} contexts/s ({:.2} ms) · {} · max base-forward probability Δ {:.2e}. Timing includes bounded prompt adaptation; synthetic windows, not held-out throughput.",
                        benchmark.contexts,
                        benchmark.iterations,
                        benchmark.compact_contexts_per_second,
                        benchmark.compact_elapsed_milliseconds,
                        benchmark.dense_contexts_per_second,
                        benchmark.dense_elapsed_milliseconds,
                        cache_note,
                        benchmark.maximum_base_probability_difference
                    ));
                    if let Some(regeneration) = &benchmark.on_demand_projection_reconstruction {
                        ui.small(format!(
                            "On-demand PRNG projection reconstruction benchmark · {:.1} contexts/s ({:.2} ms) · projection cache {} B f32 · recurrent-state payload {} B f32 · max probability Δ {:.2e}; direct scalar regeneration avoids dense cache storage at extra compute cost; payloads are not peak RAM.",
                            regeneration.contexts_per_second,
                            regeneration.elapsed_milliseconds,
                            regeneration.transient_projection_cache_f32_bytes,
                            regeneration.recurrent_state_f32_bytes,
                            regeneration.maximum_probability_difference
                        ));
                    }
                    if let Some(incremental) = &benchmark.incremental_generation {
                        ui.small(format!(
                            "Incremental-state microbenchmark · {} prefixes × {} tokens × {} passes · full recompute {:.1} vs state reuse {:.1} tokens/s · max probability Δ {:.2e} · state {} B f32 + projection cache {} B f32 (built {:.3} ms outside timed batches); before context sliding, local diagnostic only.",
                            incremental.contexts,
                            incremental.generated_tokens_per_context,
                            incremental.iterations,
                            incremental.full_recompute_tokens_per_second,
                            incremental.incremental_tokens_per_second,
                            incremental.maximum_probability_difference,
                            incremental.state_f32_bytes,
                            incremental.projection_cache_f32_bytes,
                            incremental.projection_cache_build_milliseconds
                        ));
                    }
                }
                if let Some(evolution) = &report.evolution {
                    ui.monospace(format!(
                        "Seed evolution · {} / {} candidate fits · selection loss {:.3} · final test seed {:016x}: loss {:.3}, accuracy {:.1}%{}",
                        evolution.total_candidate_fits,
                        evolution.candidates_requested,
                        evolution.evolutionary.best.validation_loss,
                        evolution.evolved_test.seed,
                        evolution.evolved_test.loss,
                        evolution.evolved_test.accuracy_percent,
                        if evolution.cancelled { " · cancelled" } else { "" }
                    ));
                    if ui
                        .add_enabled(
                            !self.corpus_training_running
                                && !evolution.evolutionary.candidates.is_empty()
                                && evolution.evolutionary.best_model != evolution.warmup_model,
                            egui::Button::new("Adopt best evolved candidate"),
                        )
                        .clicked()
                    {
                        adopt_two_phase_candidate = true;
                    }
                }
                if let Some(error) = &report.evolution_error {
                    ui.small(format!("Warmup remains available; optional seed evolution failed: {error}"));
                }
                if report.warmup.cancelled {
                    ui.small("Warmup was cancelled; the active model contains only the completed warmup epochs, unless cancellation came before the first epoch.");
                }
            }
        });
        if adopt_two_phase_candidate {
            if let Some(model) = self
                .two_phase_report
                .as_ref()
                .and_then(|report| report.evolution.as_ref())
                .map(|evolution| evolution.evolutionary.best_model.clone())
            {
                self.trained_model = Some(model);
                self.prediction_output.clear();
                self.corpus_training_status =
                    "Explicitly adopted the best evolved recurrent candidate; this remains a small character-level experimental model, not a coding-capable assistant.".to_string();
            }
        }
        ui.add_space(8.0);
        let optimizer_summary = self.seed_optimizer_comparison.as_ref().map(|report| {
            (
                format!(
                    "Shared fixed-seed SGD baseline · seed {:016x} · selection-validation loss {:.3} · next-character accuracy {:.1}%",
                    report.baseline.seed,
                    report.baseline.validation_loss,
                    report.baseline.validation_accuracy_percent
                ),
                format!(
                    "SPSA-style best observed · seed {:016x} · selection-validation loss {:.3} · accuracy {:.1}% · {} seed evaluations / {} completed updates",
                    report.spsa.best.seed,
                    report.spsa.best.validation_loss,
                    report.spsa.best.validation_accuracy_percent,
                    report.spsa.candidates.len(),
                    report.spsa.steps_completed
                ),
                format!(
                    "Evolutionary best observed · seed {:016x} · selection-validation loss {:.3} · accuracy {:.1}% · {} seed evaluations",
                    report.evolutionary.best.seed,
                    report.evolutionary.best.validation_loss,
                    report.evolutionary.best.validation_accuracy_percent,
                    report.evolutionary.candidates.len()
                ),
                format!(
                    "{} total complete fits · {} SGD epoch(s) per fit · same bounded corpus and 70/15/15 chronological split{}",
                    report.total_candidate_fits,
                    report.epochs_per_candidate,
                    if report.cancelled { " · partial run" } else { "" }
                ),
                format!(
                    "Post-search final test · {} examples · baseline seed {:016x}: loss {:.3}, accuracy {:.1}%",
                    report.independent_test.examples,
                    report.independent_test.baseline.seed,
                    report.independent_test.baseline.loss,
                    report.independent_test.baseline.accuracy_percent
                ),
                format!(
                    "Post-search final test · best SPSA seed {:016x}: loss {:.3}, accuracy {:.1}%",
                    report.independent_test.spsa_best.seed,
                    report.independent_test.spsa_best.loss,
                    report.independent_test.spsa_best.accuracy_percent
                ),
                format!(
                    "Post-search final test · best evolutionary seed {:016x}: loss {:.3}, accuracy {:.1}%",
                    report.independent_test.evolutionary_best.seed,
                    report.independent_test.evolutionary_best.loss,
                    report.independent_test.evolutionary_best.accuracy_percent
                ),
                !report.spsa.candidates.is_empty(),
                !report.evolutionary.candidates.is_empty(),
            )
        });
        let can_compare_seeds = !self.corpus_training_running
            && !self.token_projection_benchmark_running
            && !self.token_projection_cache_budget_benchmark_running
            && !self.incremental_generation_benchmark_running
            && !self.corpus_path.trim().is_empty();
        let mut adopt_spsa = false;
        let mut adopt_evolutionary = false;
        ui.group(|ui| {
            ui.heading("Matched corpus comparison · fixed seed vs. SPSA vs. evolution");
            ui.label("The baseline keeps the seed-generated ternary basis fixed and trains only the readout with SGD. Search candidates train on the first 70% of one bounded corpus snapshot; the next 15% selects candidates, and the final chronological 15% is evaluated only after all search is complete.");
            ui.small("SPSA-style here is not full-parameter MeZO: it perturbs 64 relaxed seed-bit logits, projects each perturbation back to a discrete u64, then evaluates the procedural model. Evolution mutates 1–4 seed bits from its best candidate. The shared baseline is counted once; each optimizer gets the same number of additional candidate fits and the same training-only SGD order.");
            ui.horizontal_wrapped(|ui| {
                ui.label("Starting seed (hex)");
                ui.add_enabled(
                    !self.corpus_training_running,
                    egui::TextEdit::singleline(&mut self.corpus_training_seed)
                        .desired_width(130.0),
                );
                ui.add_enabled_ui(!self.corpus_training_running, |ui| {
                    ui.add(
                        egui::Slider::new(&mut self.seed_optimizer_candidates, 2..=8)
                            .step_by(2.0)
                            .text("candidate fits / optimizer"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.seed_optimizer_epochs_per_candidate, 1..=4)
                            .text("epochs / fit"),
                    );
                });
                if ui
                    .add_enabled(
                        can_compare_seeds,
                        egui::Button::new("Run matched comparison"),
                    )
                    .clicked()
                {
                    self.spawn_seed_optimizer_comparison();
                }
            });
            ui.small("These candidates start from scratch using the seed above; the active model is left untouched during the comparison. Total work is sequential on CPU and scales with candidate count × epochs. The 1 MiB corpus/example bounds still apply; this is not a target-device peak-memory or speed measurement.");
            ui.label(&self.seed_optimizer_status);
            if let Some((
                baseline,
                spsa,
                evolutionary,
                budget,
                baseline_test,
                spsa_test,
                evolutionary_test,
                has_spsa,
                has_evolutionary,
            )) = &optimizer_summary
            {
                ui.separator();
                ui.monospace(baseline);
                ui.monospace(spsa);
                ui.monospace(evolutionary);
                ui.small(budget);
                ui.monospace(baseline_test);
                ui.monospace(spsa_test);
                ui.monospace(evolutionary_test);
                ui.small("Each method's best starts at the shared baseline; if none of its candidates score better, its reported best remains that baseline.");
                ui.colored_label(
                    egui::Color32::from_rgb(244, 190, 90),
                    "Candidate selection uses only the middle validation split; the final test is not fed into automated search. Inspecting these test scores to choose a method or tune another run turns them into selection data, so repeated decisions can overfit this fixed corpus. Scores measure next-character prediction only, not coding or general-Q&A ability.",
                );
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            !self.corpus_training_running && *has_spsa,
                            egui::Button::new("Use best SPSA result in harness"),
                        )
                        .clicked()
                    {
                        adopt_spsa = true;
                    }
                    if ui
                        .add_enabled(
                            !self.corpus_training_running && *has_evolutionary,
                            egui::Button::new("Use best evolutionary result in harness"),
                        )
                        .clicked()
                    {
                        adopt_evolutionary = true;
                    }
                });
                ui.small("Adopting a result replaces only the active in-memory harness model; it does not save a checkpoint. Pin the current model first if you want a one-click session rollback.");
            }
        });
        if adopt_spsa {
            self.adopt_seed_optimizer_model(SeedOptimizerChoice::Spsa);
        } else if adopt_evolutionary {
            self.adopt_seed_optimizer_model(SeedOptimizerChoice::Evolutionary);
        }
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("Separate toy · evolutionary seed-only XOR search");
            ui.label("This independent Rust routine mutates three deterministic u64 seeds for a 2–8–1 ternary network and scores four XOR examples. The search RNG is fixed so runs are reproducible.");
            if ui.add_enabled(!self.seed_search_running, egui::Button::new(if self.seed_search_running { "Training…" } else { "Run deterministic seed search" })).clicked() {
                self.spawn_seed_search();
            }
            if let Some(report) = &self.seed_report {
                ui.separator();
                ui.monospace(format!("Search RNG seed: {:016x}   ·   Best loss: {:.4} → {:.4}   ·   XOR accuracy: {:.0}%", report.search_seed, report.initial_best_loss, report.final_loss, report.final_accuracy_percent));
                ui.monospace(format!("{} candidates   ·   {} generations   ·   {} expanded weights   ·   best seed set: {} seeds / {} bytes (not saved)", report.candidate_evaluations, report.generations, report.expanded_weight_count, report.seed_count, report.seed_payload_bytes));
                let trajectory = report.best_loss_by_generation.iter().enumerate().step_by((report.best_loss_by_generation.len() / 12).max(1)).map(|(i, loss)| format!("{i}:{loss:.3}")).collect::<Vec<_>>().join("   ");
                ui.small(format!("Best-loss trajectory (generation: loss): {trajectory}"));
                ui.small(format!("Best seed tuple (in-memory only): {:016x} · {:016x} · {:016x}", report.best_seeds[0], report.best_seeds[1], report.best_seeds[2]));
            }
            ui.small("This search still has no corpus objective or language-model significance; its result is only shown in memory and is separate from the corpus-trained checkpoint.");
        });
        ui.add_space(8.0);
        ui.collapsing("Training roadmap · make custom kernels measurable, not magical", |ui| {
            ui.label("Next: scale model capacity, optimize bounded training batches, and evaluate held-out instruction-following, conversation, and code-edit tasks with real patch application/tests. The supervised JSONL path applies loss to assistant responses, but it is training mechanics—not an instruction-following result. Training can be cancelled between complete epochs. The current loop is a correctness-first scalar Rust reference; add capability-gated SIMD/GPU kernels only with parity tests and measured peak RAM, energy, throughput, and quality. The project remains hardware-neutral; no GPU backend or device-specific performance is assumed.");
            ui.label("The seeded basis plus learned subspace is a small hybrid demonstration, not the ambitious seed-only hypothesis. Compare held-out coding/Q&A capability and complete storage/compute costs before drawing conclusions.");
        });
    }

    fn render_service_settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("Network services");
        ui.label("Manage local endpoints here. Network exposure requires explicit configuration and strong authentication.");
        ui.add_space(8.0);
        ui.heading("Local API · OpenAI-compatible (chat completions + completions + models)");
        ui.label("Local-only by default (127.0.0.1). Network access uses a non-loopback bind address and a strong bearer token.");
        ui.small(format!("Inference backend follows the Assistant selection: {:?}.", self.assistant_backend));
        ui.horizontal_wrapped(|ui| {
            ui.label("Bind address");
            ui.add(egui::TextEdit::singleline(&mut self.api_addr).hint_text("127.0.0.1:8765").desired_width(220.0));
            ui.label("Bearer token");
            ui.add(egui::TextEdit::singleline(&mut self.api_token).password(true).hint_text("Strong token for network access").desired_width(240.0));
        });
        ui.horizontal(|ui| {
            let running = self
                .api_server
                .lock()
                .map(|g| g.is_some())
                .unwrap_or(false);
            if !running && ui.button("Start API").clicked() {
                let backend = self.assistant_backend;
                let config = api::ApiConfig {
                    addr: self.api_addr.clone(),
                    checkpoint: self.chat_ckpt_path.clone(),
                    token: if self.api_token.trim().is_empty() {
                        None
                    } else {
                        Some(self.api_token.trim().to_string())
                    },
                    backend,
                    gguf_model_path: {
                        #[cfg(not(target_os = "android"))]
                        {
                            (backend == api::BackendMode::Gguf)
                                .then(|| self.gguf_model_path.clone())
                        }
                        #[cfg(target_os = "android")]
                        {
                            None
                        }
                    },
                    #[cfg(not(target_os = "android"))]
                    gguf_runtime: if backend == api::BackendMode::Gguf {
                        self.gguf_runtime.clone()
                    } else {
                        None
                    },
                    ..Default::default()
                };
                let slot = self.api_status.clone();
                let server_slot = self.api_server.clone();
                std::thread::spawn(move || {
                    let set = |msg: String| {
                        if let Ok(mut g) = slot.lock() {
                            *g = msg;
                        }
                    };
                    match api::start_server(&config) {
                        Ok(server) => {
                            let addr = server.addr;
                            if let Ok(mut g) = server_slot.lock() {
                                *g = Some(server);
                            }
                            set(format!(
                                "Combined API running at http://{addr}/v1 ({:?} escalation backend). Pseudo-AI always runs first; API model id: orion-synthexis.",
                                config.backend
                            ));
                        }
                        Err(e) => set(format!("API start failed: {e}")),
                    }
                });
            }
            if running && ui.button("Stop API").clicked() {
                if let Ok(mut g) = self.api_server.lock() {
                    if let Some(server) = g.take() {
                        server.stop();
                    }
                }
                if let Ok(mut g) = self.api_status.lock() {
                    *g = "API stopped.".to_string();
                }
            }
        });
        {
            let status = self
                .api_status
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            ui.monospace(status);
        }

        #[cfg(not(target_os = "android"))]
        {
            ui.separator();
            ui.heading("Cloudflare Tunnel API · optional, off by default");
            ui.colored_label(egui::Color32::from_rgb(244, 190, 90), "Public endpoint warning: the optional tunnel exposes a separate unauthenticated API. Anyone with its public URL can call it.");
            ui.small(format!("Central Executive Brain: Titans + CfC + DEQ + ESN/RLS + hypernetwork routing, {} KiB resident (docs/pseudo-brain.md).", crate::pseudo_brain::resident_bytes() / 1024));
            ui.small("Pseudo-AI everywhere: unified per-surface tier attribution at GET /v1/orion-synthexis/everywhere (docs/pseudo-everywhere.md).");
            ui.label("The service binds to 127.0.0.1:8766 and exposes only Pseudo-AI + Chimera recurrence; Seeded generation, GGUF, expert/library routes, and persistent public sessions are disabled.");
            ui.horizontal(|ui| {
                ui.radio_value(
                    &mut self.cloudflare_tunnel_mode,
                    cloudflare_tunnel::TunnelMode::Quick,
                    "Quick temporary URL",
                );
                ui.radio_value(
                    &mut self.cloudflare_tunnel_mode,
                    cloudflare_tunnel::TunnelMode::AccountManaged,
                    "Account-managed hostname",
                );
            });
            let mut tunnel_running = false;
            if let Ok(mut tunnel_slot) = self.cloudflare_tunnel.lock() {
                if let Some(tunnel) = tunnel_slot.as_mut() {
                    tunnel.refresh();
                    tunnel_running = tunnel.is_running();
                    if !tunnel_running {
                        tunnel_slot.take();
                    }
                }
            }
            let starting = self
                .cloudflare_tunnel_status
                .lock()
                .map(|status| status.starts_with("Starting") || status.starts_with("Preparing"))
                .unwrap_or(false);
            ui.horizontal(|ui| {
                if !tunnel_running && !starting && ui.button("Start Cloudflare Tunnel").clicked() {
                    if let Ok(mut status) = self.cloudflare_tunnel_status.lock() {
                        *status = "Preparing isolated Chimera + Pseudo-AI API…".to_string();
                    }
                    if let Ok(mut endpoint) = self.cloudflare_tunnel_endpoint.lock() {
                        endpoint.clear();
                    }
                    let mode = self.cloudflare_tunnel_mode;
                    let checkpoint = self.chat_ckpt_path.clone();
                    let slot = self.cloudflare_tunnel.clone();
                    let status = self.cloudflare_tunnel_status.clone();
                    let endpoint = self.cloudflare_tunnel_endpoint.clone();
                    std::thread::spawn(move || {
                        match cloudflare_tunnel::CloudflareTunnel::start(
                            mode,
                            &checkpoint,
                            status.clone(),
                            endpoint.clone(),
                        ) {
                            Ok(tunnel) => {
                                if let Ok(mut active) = slot.lock() {
                                    *active = Some(tunnel);
                                }
                            }
                            Err(error) => {
                                if let Ok(mut message) = status.lock() {
                                    *message = format!("Tunnel start failed: {error}");
                                }
                            }
                        }
                    });
                }
                if tunnel_running && ui.button("Stop Cloudflare Tunnel").clicked() {
                    if let Ok(mut active) = self.cloudflare_tunnel.lock() {
                        if let Some(mut tunnel) = active.take() {
                            tunnel.stop();
                        }
                    }
                }
            });
            let endpoint = self
                .cloudflare_tunnel_endpoint
                .lock()
                .map(|endpoint| endpoint.clone())
                .unwrap_or_default();
            if !endpoint.is_empty() {
                ui.monospace(format!("Endpoint: {endpoint}"));
            }
            let status = self
                .cloudflare_tunnel_status
                .lock()
                .map(|status| status.clone())
                .unwrap_or_default();
            ui.monospace(status);
            if self.cloudflare_tunnel_mode == cloudflare_tunnel::TunnelMode::AccountManaged {
                ui.small("Named mode reads CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID, and CLOUDFLARE_TUNNEL_ID from the app environment. The existing tunnel's public-hostname ingress must route to http://127.0.0.1:8766. The API token is never entered into this UI or logged.");
            }
        }
    }

    fn render_settings_window(&mut self, context: &egui::Context) {
        if !self.settings_open {
            return;
        }
        let mut is_open = self.settings_open;
        egui::Window::new("Settings")
            .open(&mut is_open)
            .resizable(true)
            .default_width(620.0)
            .default_height(560.0)
            .show(context, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label("App-wide services and safety information. Training and model controls remain alongside their related workspace tools.");
                    ui.add_space(8.0);
                    self.render_service_settings(ui);
                    ui.separator();
                    ui.collapsing("About this prototype & safety boundaries", |ui| {
                        ui.label("Bounded research build: Chimera Layers and the Pseudo-AI tier are wired and tested end to end, but procedural models are not general-purpose assistants; capability claims should be based on measured evaluations (docs/prototype-audit-2026-12-18.md).");
                        ui.label("MCP tools are local and bounded. The assistant's project context is read locally; generated changes remain review-first. Source files are not changed unless you explicitly confirm an action.");
                        ui.label("Memory use includes the active model, hidden state, tokenizer/context, runtime, GUI, and operating system.");
                    });
                });
            });
        self.settings_open = is_open;
    }

    /// Claim the core-lab training slot, surfacing why a click did
    /// nothing when another job already holds it.
    fn claim_core_lab_training_or_note(&mut self) -> bool {
        if try_claim_core_lab_training() {
            true
        } else {
            if let Ok(mut status) = self.keimkern_status.lock() {
                *status = TRAINING_ALREADY_RUNNING.to_string();
            }
            false
        }
    }

    fn render_core_lab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Procedural core · weights generated from seeds");
        ui.label("The central experiment regenerates deterministic ternary weights from a compact seed. This screen now compares that path with compact stored trits and a dense f32 reference.");
        ui.colored_label(
            egui::Color32::from_rgb(244, 190, 90),
            "These are storage/compute experiments, not a trained language model. A small seed cannot be assumed to encode the information of a capable AI.",
        );
        ui.add_space(8.0);
        ui.group(|ui| {
            gpu::gpu_panel(ui, &mut self.gpu_panel);
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            cluster::cluster_panel(ui);
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            let role = match self.chat_role.trim() {
                "code" => keimkern::ROLE_CODE,
                "tool" => keimkern::ROLE_TOOL,
                "text" => keimkern::ROLE_TEXT,
                _ => keimkern::ROLE_CHAT,
            };
            core_multimodal::core_multimodal_panel(
                ui,
                &mut self.core_mm_panel,
                &self.chat_session,
                role,
            );
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            combined::combined_panel(
                ui,
                &self.combined_registry,
                &mut self.combined_budget_gb,
                &mut self.combined_role,
            );
            combined::agent_panel(ui, &self.combined_registry, &[], self.combined_budget_gb);
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("0 · KeimKern core — procedural seed AI (common byte/event input, native-BPE output)");
            ui.label("Every Chimera projection is W = sum of learned coefficients x seeded ternary basis tiles + learned low-rank residual. Basis tiles are generated inside the inference matvec and discarded; checkpoint = seeds + BPE tokenizer + learned coefficients. Training data here is procedurally generated tasks; see docs/keimkern-core.md for measured held-out results and limits.");
            ui.label("Role conditioning: gate-only by default; checkpoints with alpha_hyper_rank>0 use the alpha-hypernetwork — role latent generates per-projection/per-basis FiLM (gamma,beta) over alpha coefficients over the shared seed basis (chat/code/tool/text mixtures, zero-init identity). See docs/alpha-hypernetwork.md.");
            if let Ok(status) = self.keimkern_status.lock() {
                ui.monospace(status.as_str());
            }
            if ui.button("Train KeimKern core in background (300 steps) + save keimkern.ckpt").clicked()
                && self.claim_core_lab_training_or_note()
            {
                let slot = self.keimkern_status.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    set("Training KeimKern core...".to_string());
                    let tasks = keimkern::gen_tasks(8000, false, 111);
                    let tok_text: String = tasks.iter().take(3000).map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
                    let tok = match keimkern::train_tokenizer(&tok_text, 1024) {
                        Ok(tok) => tok,
                        Err(e) => { set(format!("Tokenizer training failed: {e}")); return; }
                    };
                    let mut cfg = keimkern::KeimConfig::default();
                    cfg.vocab = tok.vocabulary().len();
                    let mut model = keimkern::KeimModel::new(cfg);
                    model.tokenizer = Some(tok.clone());
                    let pool: Vec<keimkern::Example> = tasks.iter().map(|t| t.example(&tok)).collect();
                    let rep = keimkern::train(&mut model, &pool, 300, 32, 4e-3, 42, 0);
                    let held = keimkern::gen_tasks(120, true, 999_999);
                    let held_ex: Vec<keimkern::Example> = held.iter().map(|t| t.example(&tok)).collect();
                    let (loss, _) = keimkern::eval_loss_fast(&model, &held_ex);
                    if let Err(error) = model.enable_common_input_v1(32, 0.03) {
                        set(format!("Training complete (held-out loss {loss:.3}) but common-input migration failed: {error}"));
                        return;
                    }
                    match keimkern::save_checkpoint(&model, "keimkern.ckpt") {
                        Ok(bytes) => set(format!("Done: {} steps in {:.0}s, held-out loss {:.3} nats/token, KEIMKRN6 common-input checkpoint {} bytes (learned {} B, logical generated weights {}).", rep.steps, rep.seconds, loss, bytes, model.learned_bytes(), model.logical_weights)),
                        Err(e) => set(format!("Training done (held-out loss {loss:.3}) but checkpoint save failed: {e}")),
                    }
                });
            }

            ui.separator();
            ui.heading("Chat / coding harness · core inference (streaming, persistent Chimera state)");
            ui.label("Loads a KeimKern checkpoint and chats with streaming tokens. Per-agent Chimera state persists across turns at constant bytes (no KV growth); switching role re-conditions the hypernetwork latent without resetting state. Role=code with a project folder uses the coding-harness prompt (retrieved context, unified-diff contract); generated patches can be checked with the existing sandbox/agent patch checker. Tool-role JSON output is parsed and shown, never executed without your action.");
            ui.horizontal(|ui| {
                ui.label("Checkpoint:");
                ui.text_edit_singleline(&mut self.chat_ckpt_path);
                ui.label("Role (chat/code/tool/text):");
                ui.text_edit_singleline(&mut self.chat_role);
            });
            ui.horizontal(|ui| {
                ui.label("Project folder (code role, optional):");
                ui.text_edit_singleline(&mut self.chat_project_path);
            });
            ui.horizontal(|ui| {
                ui.add(egui::Slider::new(&mut self.chat_temperature, 0.0..=1.5).text("temperature"));
                ui.add(egui::Slider::new(&mut self.chat_top_p, 0.1..=1.0).text("top-p"));
            });
            ui.horizontal(|ui| {
                if ui.button("Load checkpoint + reset state").clicked() {
                    let slot = self.keimkern_status.clone();
                    let session = self.chat_session.clone();
                    let path = self.chat_ckpt_path.clone();
                    std::thread::spawn(move || {
                        let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                        match keimkern::load_checkpoint(&path) {
                            Ok(mut model) => {
                                let migrated = model.common_input_version().is_none();
                                if let Err(error) = model.enable_common_input_v1(32, 0.03) {
                                    set(format!("Checkpoint loaded but common-input migration failed: {error}"));
                                    return;
                                }
                                let state = model.new_state(keimkern::ROLE_CHAT);
                                let persistence = if migrated { " Legacy checkpoint migrated in memory; use Save checkpoint to persist KEIMKRN6." } else { "" };
                                let msg = format!("Loaded {path}: learned {} B, logical weights {}, state {} B/agent, vocab {}, common input v{}.{persistence}",
                                    model.learned_bytes(), model.logical_weights,
                                    model.state_bytes_per_agent(),
                                    model.tokenizer.as_ref().map(|t| t.vocabulary().len()).unwrap_or(0),
                                    model.common_input_version().unwrap_or(0));
                                if let Ok(mut g) = session.lock() { *g = Some((model, state)); }
                                set(msg);
                            }
                            Err(e) => set(format!("Checkpoint load failed: {e}")),
                        }
                    });
                }
                if ui.button("Save checkpoint").clicked() {
                    let slot = self.keimkern_status.clone();
                    let session = self.chat_session.clone();
                    let path = self.chat_ckpt_path.clone();
                    std::thread::spawn(move || {
                        let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                        match session.lock() {
                            Ok(g) => match g.as_ref() {
                                Some((model, _)) => match keimkern::save_checkpoint(model, &path) {
                                    Ok(bytes) => set(format!("Saved {path} ({bytes} bytes).")),
                                    Err(e) => set(format!("Save failed: {e}")),
                                },
                                None => set("No checkpoint loaded.".to_string()),
                            },
                            Err(_) => set("Session lock poisoned.".to_string()),
                        }
                    });
                }
                if ui.button("Upgrade checkpoint + train JEPA & TTT-E2E (300 steps)").clicked()
                    && self.claim_core_lab_training_or_note()
                {
                    let slot = self.keimkern_status.clone();
                    let session = self.chat_session.clone();
                    let source_path = self.chat_ckpt_path.clone();
                    let output_path = format!("{source_path}.jepa-ttt-e2e.ckpt");
                    self.chat_ckpt_path = output_path.clone();
                    std::thread::spawn(move || {
                        let _training_guard = TrainingJobGuard;
                        let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                        set(format!("Loading {source_path}; upgrading and jointly training JEPA + TTT-E2E for 300 steps..."));
                        match keimkern::upgrade_checkpoint_and_train_joint(&source_path, &output_path) {
                            Ok((model, report, bytes)) => {
                                let state = model.new_state(keimkern::ROLE_CHAT);
                                if let Ok(mut g) = session.lock() { *g = Some((model, state)); }
                                set(format!(
                                    "Upgraded and jointly trained JEPA + TTT-E2E for {} steps in {:.0}s; both parameter groups updated. Saved KEIMKRN6 common-input checkpoint {output_path} ({bytes} bytes). Source checkpoint preserved.",
                                    report.steps, report.seconds
                                ));
                            }
                            Err(e) => set(format!("JEPA + TTT-E2E upgrade/train/save failed: {e}")),
                        }
                    });
                }
                if ui.button("Clear transcript").clicked() {
                    if let Ok(mut g) = self.chat_transcript.lock() { g.clear(); }
                }
            });
            ui.text_edit_multiline(&mut self.chat_prompt);
            if ui.button("Send (streaming)").clicked() && self.claim_core_lab_training_or_note() {
                let slot = self.keimkern_status.clone();
                let session = self.chat_session.clone();
                let transcript = self.chat_transcript.clone();
                let user_prompt = self.chat_prompt.clone();
                let role_name = self.chat_role.clone();
                let project = self.chat_project_path.clone();
                let checkpoint_path = self.chat_ckpt_path.clone();
                let temperature = self.chat_temperature;
                let top_p = self.chat_top_p;
                std::thread::spawn(move || {
                    // Slot claimed on click; guard moves into the
                    // post-answer training thread below.
                    let training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let role = match role_name.as_str() {
                        "code" => keimkern::ROLE_CODE,
                        "tool" => keimkern::ROLE_TOOL,
                        "text" => keimkern::ROLE_TEXT,
                        _ => keimkern::ROLE_CHAT,
                    };
                    let prompt = if role == keimkern::ROLE_CODE && !project.is_empty() {
                        match agent::make_coding_prompt(std::path::Path::new(&project), &user_prompt) {
                            Ok(p) => p,
                            Err(e) => { set(format!("Coding prompt failed: {e}")); return; }
                        }
                    } else {
                        format!("{user_prompt}\n")
                    };
                    if let Ok(mut g) = transcript.lock() {
                        g.push_str(&format!("\n[{role_name}] {user_prompt}\n> "));
                    }
                    let mut guard = match session.lock() {
                        Ok(g) => g,
                        Err(_) => { set("Session lock poisoned.".to_string()); return; }
                    };
                    let Some((model, state)) = guard.as_mut() else {
                        set("Load a checkpoint first.".to_string());
                        return;
                    };
                    let training_session = session.clone();
                    let training_slot = slot.clone();
                    let params = keimkern::SamplingParams {
                        temperature, top_p, max_tokens: 160,
                        stop: vec!["\n\n".into()],
                        ..Default::default()
                    };
                    let tr = transcript.clone();
                    let rep = keimkern::generate_streaming(
                        model, state, Some(role), &prompt, &params,
                        |piece| {
                            if let Ok(mut g) = tr.lock() { g.push_str(piece); }
                            true
                        },
                    );
                    if let Ok(mut g) = transcript.lock() {
                        if role == keimkern::ROLE_TOOL {
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(rep.text.trim()) {
                                g.push_str(&format!("\n[parsed tool call, not executed: {v}]"));
                            }
                        }
                        g.push('\n');
                    }
                    let answer = rep.text.clone();
                    set(format!("Generated {} tokens in {:.2}s ({:.1} tok/s), state {} B/agent, stopped: {}.",
                        rep.tokens, rep.seconds, rep.tok_per_sec, rep.state_bytes, rep.stopped_by));
                    drop(guard);
                    std::thread::spawn(move || {
                        let _training_guard = training_guard;
                        let set_training = |msg: String| {
                            if let Ok(mut guard) = training_slot.lock() {
                                *guard = msg;
                            }
                        };
                        let mut guard = match training_session.lock() {
                            Ok(guard) => guard,
                            Err(_) => {
                                set_training("Online Chimera update skipped: session lock poisoned.".to_string());
                                return;
                            }
                        };
                        let Some((model, _state)) = guard.as_mut() else {
                            set_training("Online Chimera update skipped: no checkpoint is loaded.".to_string());
                            return;
                        };
                        match keimkern::train_online_turn_and_save(
                            model,
                            &user_prompt,
                            &answer,
                            role,
                            &checkpoint_path,
                        ) {
                            Ok((report, bytes)) => set_training(format!(
                                "Post-answer Chimera update saved: {} steps, {} target tokens, loss {:.5}, checkpoint {checkpoint_path} ({bytes} bytes).",
                                report.steps, report.tokens, report.final_loss
                            )),
                            Err(error) => set_training(format!(
                                "Post-answer training failed: {error}"
                            )),
                        }
                    });
                });
            }
            if ui.button("Check last output as patch (agent checker, no apply)").clicked() {
                let slot = self.keimkern_status.clone();
                let transcript = self.chat_transcript.clone();
                let project = self.chat_project_path.clone();
                std::thread::spawn(move || {
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let text = transcript.lock().map(|g| g.clone()).unwrap_or_default();
                    match agent::extract_git_diff(&text)
                        .and_then(|diff| agent::check_git_patch(std::path::Path::new(&project), &diff))
                    {
                        Ok(msg) => set(format!("Patch check: {msg}")),
                        Err(e) => set(format!("Patch check failed: {e}")),
                    }
                });
            }
            {
                // Clone only on change; render from the cache.
                if let Ok(guard) = self.chat_transcript.lock() {
                    let fingerprint = transcript_fingerprint(&guard);
                    if fingerprint != self.chat_transcript_cache.0 {
                        self.chat_transcript_cache = (fingerprint, guard.clone());
                    }
                }
                let transcript = &self.chat_transcript_cache.1;
                ui.monospace(if transcript.is_empty() {
                    "(transcript empty)"
                } else {
                    transcript.as_str()
                });
                // Streaming pieces arrive from a worker thread; poll
                // at 5 Hz instead of busy-repainting every frame.
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(200));
            }

            ui.separator();
            ui.heading("Seedified teacher · library model trains the core");
            ui.label("A seedified library model (sidecar dir with teacher.json + config.json + tokenizer.json) reconstructs and generates teacher answers natively; multi-teacher distillation then trains the core vs a no-teacher control. Teacher JSONL + report land in the working directory.");
            if ui.button("Run seedified-teacher pipeline (SmolLM2-135M sidecar)").clicked()
                && self.claim_core_lab_training_or_note()
            {
                let slot = self.keimkern_status.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    set("Seedified teacher generating + distilling...".to_string());
                    let cfg = teacher::PipelineConfig {
                        sidecar_dir: "/home/hatch/workspace/seedify-library/teachers/SmolLM2-135M".into(),
                        out_jsonl: "teacher-records.jsonl".into(),
                        out_checkpoint: "keimkern-teacher-distilled.ckpt".into(),
                        n_general: 32, n_procedural: 48, max_new_tokens: 48,
                        steps: 200, student_vocab: 1024, reuse_records: false,
                    };
                    match teacher::run_teacher_pipeline(&cfg) {
                        Ok(rep) => set(format!(
                            "Teacher {}: {} records, {:.1} tok/s gen, held-out {:.3} -> {:.3} distilled (control {:.3}); saved keimkern-teacher-distilled.ckpt + teacher-records.jsonl.",
                            rep.teacher, rep.records, rep.gen_tok_per_sec,
                            rep.student_heldout_before, rep.student_heldout_after_distill,
                            rep.student_heldout_control)),
                        Err(e) => set(format!("Teacher pipeline failed: {e}")),
                    }
                });
            }

            ui.separator();
            ui.heading("Seedify import · GGUF/Safetensors -> seeds + quantized coefficients");
            ui.label("Compresses an existing model's weights per block (seed search + least-squares coefficients). Supported: Safetensors F32/F16/BF16, GGUF F32/F16/BF16/Q8_0; other quant types fail with a clear error. The seedified file is a derivative of the source weights — the source license travels with it. It reconstructs/exports back to Safetensors; arbitrary-architecture inference in KeimKern is not claimed.");
            ui.horizontal(|ui| {
                ui.label("Model file:");
                ui.text_edit_singleline(&mut self.seedify_path);
            });
            ui.label("Tier default (Stanley 2026-12-12): flagship/teacher = entropy-4bit + G128 (generation-usable, ~3.24 effective bpw target); bulk archive = seed 3bpw v2; native binary/ternary = seeded at native bpw.");
            if ui.button("Seedify FLAGSHIP tier (entropy-4bit + G128) -> seedified.keimf4g").clicked() && self.claim_core_lab_training_or_note() {
                let slot = self.keimkern_status.clone();
                let path = self.seedify_path.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    match seedify::parse_model_file(&path) {
                        Ok(tensors) => {
                            let ft: Vec<seedify_frontier::FlagshipTensor> = tensors.into_iter()
                                .map(|t| seedify_frontier::FlagshipTensor {
                                    name: t.name, shape: t.shape, data: t.data }).collect();
                            let (blob, rep) = seedify_frontier::flagship_encode(&ft);
                            match std::fs::write("seedified.keimf4g", &blob) {
                                Ok(()) => set(format!("Flagship tier: {} bytes, {:.3} effective bpw, cosine {:.4}, {} raw tensors. Saved seedified.keimf4g.", rep.file_bytes, rep.effective_bpw, rep.cosine, rep.raw_tensors)),
                                Err(e) => set(format!("Flagship seedify write failed: {e}")),
                            }
                        }
                        Err(e) => set(format!("Flagship seedify error: {e}")),
                    }
                });
            }
            if ui.button("Seedify archive tier (seed 3bpw) -> seedified.keimseed").clicked() && self.claim_core_lab_training_or_note() {
                let slot = self.keimkern_status.clone();
                let path = self.seedify_path.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let source_bytes = std::fs::metadata(&path).map(|m| m.len() as usize).unwrap_or(0);
                    match seedify::parse_model_file(&path) {
                        Ok(tensors) => {
                            let (ckpt, report) = seedify::seedify(&tensors, &seedify::SeedifyConfig::default(), source_bytes);
                            match std::fs::write("seedified.keimseed", seedify::serialize_seed_checkpoint(&ckpt)) {
                                Ok(()) => set(format!("Seedified: {} -> {} bytes ({:.2} bits/weight), MSE {:.3e}, cosine {:.4}. Saved seedified.keimseed.", report.source_bytes, report.checkpoint_bytes, report.bits_per_weight, report.mse, report.cosine)),
                                Err(e) => set(format!("Seedify write failed: {e}")),
                            }
                        }
                        Err(e) => set(format!("Seedify error: {e}")),
                    }
                });
            }
            if ui.button("Reconstruct seedified.keimseed -> reconstructed.safetensors").clicked() {
                let slot = self.keimkern_status.clone();
                std::thread::spawn(move || {
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    match std::fs::read("seedified.keimseed").map_err(|e| e.to_string())
                        .and_then(|b| seedify::deserialize_seed_checkpoint(&b)) {
                        Ok(ckpt) => {
                            let tensors: Vec<seedify::Tensor> = (0..ckpt.tensors.len())
                                .map(|i| seedify::reconstruct_tensor(&ckpt, i)).collect();
                            match std::fs::write("reconstructed.safetensors", seedify::write_safetensors(&tensors)) {
                                Ok(()) => set(format!("Reconstructed {} tensors -> reconstructed.safetensors", tensors.len())),
                                Err(e) => set(format!("Reconstruct write failed: {e}")),
                            }
                        }
                        Err(e) => set(format!("Reconstruct error: {e}")),
                    }
                });
            }
            ui.separator();
            ui.heading("Seedified library + router · weight merging · multi-teacher");
            ui.label("Library index (keimkern-library.json) lists seedified checkpoints with role tags (general/coding/reasoning/tool/multimodal), license, bpw and reconstruction error. The router selects per task for reconstruction/export/distillation-source/fit-source roles — KeimKern does not natively run arbitrary architectures. Weight merging is same-architecture only and refuses mismatches. Multi-teacher distillation mixes two teacher JSONL files with per-teacher held-out tracking in the status line.");
            ui.horizontal(|ui| {
                ui.label("Route role:");
                ui.text_edit_singleline(&mut self.library_role);
                ui.label("Merge partner / teacher 2 file:");
                ui.text_edit_singleline(&mut self.merge_path);
            });
            if ui.button("Route from keimkern-library.json (under 8 GB)").clicked() {
                let slot = self.keimkern_status.clone();
                let role = self.library_role.clone();
                std::thread::spawn(move || {
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    match library::Library::load("keimkern-library.json") {
                        Ok(lib) => match library::route(&lib, &library::RouteRequest {
                            role: role.clone(), max_checkpoint_bytes: 8_000_000_000, min_context_tokens: 0,
                        }) {
                            Some((e, reason)) => set(format!("Routed role={role} -> {} ({}) [{}]", e.id, e.path, reason)),
                            None => set(format!("No library entry fits role={role} under 8 GB.")),
                        },
                        Err(e) => set(format!("Library load error: {e} (seedify a model and add it, or run mechanisms-demo)")),
                    }
                });
            }
            if ui.button("Merge model file + merge partner (linear) -> merged.safetensors").clicked() {
                let slot = self.keimkern_status.clone();
                let a_path = self.seedify_path.clone();
                let b_path = self.merge_path.clone();
                std::thread::spawn(move || {
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let load = |p: &str| -> Result<Vec<seedify::Tensor>, String> {
                        if p.ends_with(".keimseed") {
                            let bytes = std::fs::read(p).map_err(|e| e.to_string())?;
                            let ck = seedify::deserialize_seed_checkpoint(&bytes)?;
                            Ok((0..ck.tensors.len()).map(|i| seedify::reconstruct_tensor(&ck, i)).collect())
                        } else {
                            seedify::parse_model_file(p)
                        }
                    };
                    match (load(&a_path), load(&b_path)) {
                        (Ok(a), Ok(b)) => match library::merge_tensors(&[a, b], &[1.0, 1.0], library::MergeMethod::Linear) {
                            Ok((merged, rep)) => match std::fs::write("merged.safetensors", seedify::write_safetensors(&merged)) {
                                Ok(()) => set(format!("Merged {} tensors / {} weights -> merged.safetensors; vs parents: {:?}", rep.tensors, rep.weights, rep.vs_parents)),
                                Err(e) => set(format!("Merge write failed: {e}")),
                            },
                            Err(e) => set(format!("Merge refused: {e}")),
                        },
                        (Err(e), _) | (_, Err(e)) => set(format!("Merge import error: {e}")),
                    }
                });
            }
            if ui.button("Multi-teacher distill (teacher JSONL + merge-partner JSONL) -> keimkern-multi.ckpt").clicked() && self.claim_core_lab_training_or_note() {
                let slot = self.keimkern_status.clone();
                let p1 = self.teacher_path.clone();
                let p2 = self.merge_path.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let read_records = |p: &str| -> Vec<(String, String)> {
                        std::fs::read_to_string(p).unwrap_or_default().lines()
                            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                            .map(|v| (v["prompt"].as_str().unwrap_or("").to_string(),
                                      v["answer"].as_str().unwrap_or("").to_string()))
                            .collect()
                    };
                    let r1 = read_records(&p1);
                    let r2 = read_records(&p2);
                    if r1.is_empty() || r2.is_empty() {
                        set("Multi-teacher needs two non-empty teacher JSONL files.".to_string());
                        return;
                    }
                    let combined: Vec<(String, String, String)> = r1.iter().map(|(p, a)| ("teacher-1".into(), p.clone(), a.clone()))
                        .chain(r2.iter().map(|(p, a)| ("teacher-2".into(), p.clone(), a.clone()))).collect();
                    let (kept, dropped) = keimkern::dedup_teacher_records(combined);
                    let tok_text: String = kept.iter().map(|(_, p, a)| format!("{p}{a}\n")).collect();
                    let tok = match keimkern::train_tokenizer(&tok_text, 1024) {
                        Ok(t) => t,
                        Err(e) => { set(format!("Tokenizer failed: {e}")); return; }
                    };
                    let mut cfg = keimkern::KeimConfig::default();
                    cfg.vocab = tok.vocabulary().len();
                    let mut model = keimkern::KeimModel::new(cfg);
                    model.tokenizer = Some(tok.clone());
                    let mk_teacher = |name: &str, recs: &[(String, String)]| {
                        let split = recs.len() / 5;
                        let to_ex = |p: &String, a: &String| {
                            let task = keimkern::Task { family: "distill", prompt: p.clone(), answer: a.clone(), role: keimkern::ROLE_CHAT };
                            task.example(&tok)
                        };
                        keimkern::TeacherSpec {
                            name: name.into(), source_type: "teacher-jsonl".into(), weight: 1.0,
                            records: recs[split..].iter().map(|(p, a)| (to_ex(p, a), Vec::new())).collect(),
                            heldout: recs[..split].iter().map(|(p, a)| to_ex(p, a)).collect(),
                        }
                    };
                    let teachers = vec![mk_teacher("teacher-1", &r1), mk_teacher("teacher-2", &r2)];
                    let rep = keimkern::train_multi_distill(&mut model, &teachers, 1.0, 300, 32, 4e-3, 5, 0);
                    match keimkern::save_checkpoint(&model, "keimkern-multi.ckpt") {
                        Ok(bytes) => set(format!("Multi-teacher distilled {} steps -> keimkern-multi.ckpt ({} bytes); conflicts dropped {}; per-teacher held-out: {:?}", rep.steps, bytes, dropped, rep.per_teacher)),
                        Err(e) => set(format!("Multi-distill done but save failed: {e}")),
                    }
                });
            }
            ui.separator();
            ui.heading("Teacher distillation + middle path (fit-then-fine-tune)");
            ui.label("Teacher JSONL: one {\"prompt\": ..., \"answer\": ..., \"topk\": [[[token, prob], ...], ...]} per line (topk optional). External teachers (e.g. your Heretic/Huihui builds run elsewhere) teach via this file — no foreign inference engine is embedded. Loss = CE to teacher answers + KL to teacher top-k. Middle path fits alpha/U/V to tensors in the model file above whose names/shapes match core projections (sm.q, ttt.v, head, ...), then fine-tunes by distillation.");
            ui.horizontal(|ui| {
                ui.label("Teacher JSONL:");
                ui.text_edit_singleline(&mut self.teacher_path);
            });
            if ui.button("Distill from teacher JSONL (300 steps) -> keimkern-distilled.ckpt").clicked() && self.claim_core_lab_training_or_note() {
                let slot = self.keimkern_status.clone();
                let path = self.teacher_path.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let text = match std::fs::read_to_string(&path) {
                        Ok(t) => t,
                        Err(e) => { set(format!("Teacher file error: {e}")); return; }
                    };
                    let mut records = Vec::new();
                    for line in text.lines() {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                            records.push((v["prompt"].as_str().unwrap_or("").to_string(),
                                          v["answer"].as_str().unwrap_or("").to_string()));
                        }
                    }
                    if records.is_empty() { set("Teacher file had no usable records.".to_string()); return; }
                    let tok_text: String = records.iter().map(|(p, a)| format!("{p}{a}\n")).collect();
                    let tok = match keimkern::train_tokenizer(&tok_text, 1024) {
                        Ok(t) => t,
                        Err(e) => { set(format!("Tokenizer failed: {e}")); return; }
                    };
                    let mut cfg = keimkern::KeimConfig::default();
                    cfg.vocab = tok.vocabulary().len();
                    let mut model = keimkern::KeimModel::new(cfg);
                    model.tokenizer = Some(tok.clone());
                    let pool: Vec<(keimkern::Example, keimkern::SoftTargets)> = records.iter().map(|(p, a)| {
                        let task = keimkern::Task { family: "distill", prompt: p.clone(), answer: a.clone(), role: keimkern::ROLE_CHAT };
                        (task.example(&tok), Vec::new())
                    }).collect();
                    let rep = keimkern::train_distill(&mut model, &pool, 1.0, 300, 32, 4e-3, 5, 0);
                    match keimkern::save_checkpoint(&model, "keimkern-distilled.ckpt") {
                        Ok(bytes) => set(format!("Distilled {} steps in {:.0}s from {} teacher records -> keimkern-distilled.ckpt ({} bytes).", rep.steps, rep.seconds, records.len(), bytes)),
                        Err(e) => set(format!("Distill done but save failed: {e}")),
                    }
                });
            }
            if ui.button("Middle path: fit projections from model file + distill fine-tune").clicked() && self.claim_core_lab_training_or_note() {
                let slot = self.keimkern_status.clone();
                let model_path = self.seedify_path.clone();
                let teacher_path = self.teacher_path.clone();
                std::thread::spawn(move || {
                    let _training_guard = TrainingJobGuard;
                    let set = |msg: String| { if let Ok(mut g) = slot.lock() { *g = msg; } };
                    let tensors = match seedify::parse_model_file(&model_path) {
                        Ok(t) => t,
                        Err(e) => { set(format!("Fit import error: {e}")); return; }
                    };
                    let tasks = keimkern::gen_tasks(2000, false, 111);
                    let tok_text: String = tasks.iter().take(1000).map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
                    let tok = match keimkern::train_tokenizer(&tok_text, 1024) {
                        Ok(t) => t,
                        Err(e) => { set(format!("Tokenizer failed: {e}")); return; }
                    };
                    let mut cfg = keimkern::KeimConfig::default();
                    cfg.vocab = tok.vocabulary().len();
                    let mut model = keimkern::KeimModel::new(cfg);
                    model.tokenizer = Some(tok.clone());
                    let mut notes = Vec::new();
                    for t in &tensors {
                        match model.fit_projection(&t.name, &t.data, 8) {
                            Ok((before, after)) => notes.push(format!("{} MSE {:.3e}->{:.3e}", t.name, before, after)),
                            Err(e) => notes.push(format!("skip {} ({e})", t.name)),
                        }
                    }
                    if let Ok(text) = std::fs::read_to_string(&teacher_path) {
                        let pool: Vec<(keimkern::Example, keimkern::SoftTargets)> = text.lines()
                            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                            .map(|v| {
                                let task = keimkern::Task { family: "distill",
                                    prompt: v["prompt"].as_str().unwrap_or("").to_string(),
                                    answer: v["answer"].as_str().unwrap_or("").to_string(),
                                    role: keimkern::ROLE_CHAT };
                                (task.example(&tok), Vec::new())
                            }).collect();
                        if !pool.is_empty() {
                            keimkern::train_distill(&mut model, &pool, 1.0, 300, 32, 4e-3, 5, 0);
                            notes.push("fine-tuned 300 distill steps".to_string());
                        }
                    }
                    match keimkern::save_checkpoint(&model, "keimkern-fitted.ckpt") {
                        Ok(bytes) => set(format!("Middle path done -> keimkern-fitted.ckpt ({} bytes). {}", bytes, notes.join("; "))),
                        Err(e) => set(format!("Fit done ({}) but save failed: {e}", notes.join("; "))),
                    }
                });
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("1 · Seed-generated vs. 1.6-bit packed vs. dense weights");
            ui.label("Runs one 256 × 192 ternary linear operation three ways: generate each weight from a seed, decode five packed ternary weights per byte, or use a stored f32 matrix.");
            if ui.add_enabled(!self.benchmark_running, egui::Button::new(if self.benchmark_running { "Benchmark running…" } else { "Run three-way weight benchmark" })).clicked() {
                self.spawn_weight_benchmark();
            }
            if let Some(report) = &self.benchmark_report {
                ui.separator();
                ui.monospace(format!("Operation: {} → {}   •   Weights: {}   •   Seed: {} B   •   Packed trits: {} B   •   Dense f32: {} B", report.input_width, report.output_width, report.generated_weight_count, report.seed_payload_bytes, report.packed_ternary_weight_bytes, report.dense_f32_weight_bytes));
                ui.monospace(format!("5 trits/byte = 1.6 bits/weight   •   Active input/output vectors: {} B", report.activation_payload_bytes));
                ui.monospace(format!("Max output difference vs dense: generated {:.6}   •   packed {:.6}", report.maximum_output_difference, report.maximum_packed_output_difference));
                ui.monospace(format!("8 runs: generated {:.3} ms   •   packed {:.3} ms   •   dense {:.3} ms", report.procedural_elapsed.as_secs_f64() * 1000.0, report.packed_ternary_elapsed.as_secs_f64() * 1000.0, report.materialized_elapsed.as_secs_f64() * 1000.0));
                ui.small("The packed representation is a toy codec, not a trained BitNet model or a claim that these runtimes match optimized low-bit kernels. Sizes count parameter/vector payloads only, not total RAM/VRAM.");
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("2 · Evolve seeds on a toy reasoning task");
            ui.label("A bounded evolutionary search mutates three u64 seeds for a tiny 2–8–1 network and scores the four XOR examples. The dense ternary weights are regenerated for every candidate evaluation.");
            if ui.add_enabled(!self.seed_search_running, egui::Button::new(if self.seed_search_running { "Seed search running…" } else { "Run seed-only XOR search" })).clicked() {
                self.spawn_seed_search();
            }
            if let Some(report) = &self.seed_report {
                ui.separator();
                ui.monospace(format!("Loss: {:.4} → {:.4}   •   XOR accuracy: {:.0}%   •   {} candidates across {} generations", report.initial_best_loss, report.final_loss, report.final_accuracy_percent, report.candidate_evaluations, report.generations));
                ui.monospace(format!("Stored: {} seeds / {} bytes   •   Expanded connection weights: {}   •   Best seed set: {:016x}, {:016x}, {:016x}", report.seed_count, report.seed_payload_bytes, report.expanded_weight_count, report.best_seeds[0], report.best_seeds[1], report.best_seeds[2]));
                ui.small("This only demonstrates that a seed parameterization can be searched on a four-example task; it says nothing about learning natural language, APIs, or multi-file code.");
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("3 · Layer-at-a-time disk streaming with read-ahead");
            ui.label("Creates a temporary file of packed ternary layers, then reads each layer through a bounded channel while a worker prepares the next layer. The temporary file is removed after the run.");
            if ui.add_enabled(!self.streaming_running, egui::Button::new(if self.streaming_running { "Streaming…" } else { "Run bounded layer-stream demo" })).clicked() {
                self.spawn_layer_streaming();
            }
            if let Some(report) = &self.streaming_report {
                ui.separator();
                ui.monospace(format!("{} layers × {} trits/layer   •   File: {} bytes   •   Layer payload: {} bytes   •   Max app-owned layer buffers: {} bytes", report.layer_count, report.weights_per_layer, report.total_file_bytes, report.bytes_per_layer, report.max_application_layer_buffer_bytes));
                ui.monospace(format!("Read + touch: {:.3} ms   •   Checksum: {:016x}", report.elapsed.as_secs_f64() * 1000.0, report.checksum));
                ui.small("This exercises bounded asynchronous file reads, not a full model inference loop. The OS page cache, thread stack, runtime, and allocator are outside the buffer count; repeated reads can be served from cache.");
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("4 · Seed-approximation and hypernetwork diagnostics (bounded)");
            ui.label("Deterministic local demos: compare seed-search MSE/payload across PRNG integer schemes, block-scaled quinary, and a coordinate hypernetwork; then measure hypernetwork on-the-fly vs row-block vs dense reconstruction. Not training, not a compression/model-quality claim.");
            if ui.button("Run approximation comparison (16×12, 128 candidates)").clicked() {
                match procedural::run_approximation_scheme_comparison() {
                    Ok(report) => {
                        self.approximation_comparison_report = Some(report);
                        self.core_status = "Seed-approximation comparison complete (deterministic bounded demo).".to_string();
                    }
                    Err(error) => {
                        self.core_status = format!("Seed-approximation comparison failed: {error}");
                    }
                }
            }
            if let Some(report) = &self.approximation_comparison_report {
                ui.separator();
                ui.monospace(format!(
                    "Target: {}×{}   •   candidates/scheme: {}   •   seed payload: 8 B per family",
                    report.input_width, report.output_width, report.candidates_per_scheme
                ));
                for candidate in &report.reports {
                    ui.monospace(format!(
                        "{}: best MSE {:.6} (initial {:.6})   •   dense {} B   •   seed {:016x}",
                        candidate.name,
                        candidate.best_mean_squared_error,
                        candidate.initial_mean_squared_error,
                        candidate.dense_f32_payload_bytes,
                        candidate.best_seed
                    ));
                }
            }
            ui.add_space(6.0);
            if ui.button("Run hypernetwork reconstruction benchmark (16×12, hidden=4)").clicked() {
                match procedural::run_hypernetwork_reconstruction_benchmark(16, 12, 4, 4) {
                    Ok(report) => {
                        self.hypernetwork_benchmark_report = Some(report);
                        self.core_status = "Hypernetwork reconstruction benchmark complete (local CPU microbenchmark).".to_string();
                    }
                    Err(error) => {
                        self.core_status = format!("Hypernetwork reconstruction benchmark failed: {error}");
                    }
                }
            }
            if let Some(report) = &self.hypernetwork_benchmark_report {
                ui.separator();
                ui.monospace(format!(
                    "Hypernetwork: {}→{} (hidden {}, features {})   •   weights {}   •   generator params {}   •   seed {} B   •   dense {} B",
                    report.input_width,
                    report.output_width,
                    report.generator_hidden_width,
                    report.coordinate_features.label(),
                    report.weight_count,
                    report.generator_parameter_count,
                    report.seed_payload_bytes,
                    report.dense_f32_payload_bytes
                ));
                ui.monospace(format!(
                    "Row block {} ({} B transient)   •   max diff vs dense: on-the-fly {:.6}, row-block {:.6}",
                    report.row_block,
                    report.row_block_payload_bytes,
                    report.maximum_on_the_fly_difference,
                    report.maximum_row_block_difference
                ));
                ui.monospace(format!(
                    "8 runs: on-the-fly {:.3} ms   •   row-block materialized {:.3} ms   •   dense materialized {:.3} ms",
                    report.on_the_fly_elapsed.as_secs_f64() * 1000.0,
                    report.row_block_elapsed.as_secs_f64() * 1000.0,
                    report.dense_materialized_elapsed.as_secs_f64() * 1000.0
                ));
                ui.small("The hypernetwork generator is seed-derived and deterministic here (not trained meta-learning). Timings are local host measurements, not peak-RAM or model-quality evidence.");
            }
            ui.add_space(6.0);
            let has_model = self.trained_model.is_some();
            if ui.add_enabled(has_model, egui::Button::new("Run model-shaped readout-basis scheme comparison (64 candidates)")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    match training::compare_model_readout_basis_approximation_schemes(&model, 64, 0x5EED_0000_0000_0001) {
                        Ok(report) => {
                            self.model_readout_scheme_comparison_report = Some(report);
                            self.core_status = "Model readout-basis scheme comparison complete (read-only diagnostic).".to_string();
                        }
                        Err(error) => {
                            self.core_status = format!("Model readout-basis scheme comparison failed: {error}");
                        }
                    }
                }
            }
            if let Some(report) = &self.model_readout_scheme_comparison_report {
                ui.separator();
                ui.monospace(format!(
                    "Model readout basis: {}×{}   •   candidates/scheme: {}",
                    report.input_width, report.output_width, report.candidates_per_scheme
                ));
                for candidate in &report.reports {
                    ui.monospace(format!(
                        "{}: best MSE {:.6} (initial {:.6})   •   dense {} B   •   seed {:016x}",
                        candidate.name,
                        candidate.best_mean_squared_error,
                        candidate.initial_mean_squared_error,
                        candidate.dense_f32_payload_bytes,
                        candidate.best_seed
                    ));
                }
            }
            if ui.add_enabled(has_model, egui::Button::new("Run model-shaped projection-basis scheme comparison (64 candidates)")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    match training::compare_model_projection_basis_approximation_schemes(&model, 64, 0x5EED_0000_0000_0001) {
                        Ok(report) => {
                            self.model_projection_scheme_comparison_report = Some(report);
                            self.core_status = "Model projection-basis scheme comparison complete (read-only diagnostic).".to_string();
                        }
                        Err(error) => {
                            self.core_status = format!("Model projection-basis scheme comparison failed: {error}");
                        }
                    }
                }
            }
            if let Some(report) = &self.model_projection_scheme_comparison_report {
                ui.separator();
                ui.monospace(format!(
                    "Model projection basis: {}×{}   •   candidates/scheme: {}",
                    report.input_width, report.output_width, report.candidates_per_scheme
                ));
                for candidate in &report.reports {
                    ui.monospace(format!(
                        "{}: best MSE {:.6} (initial {:.6})   •   dense {} B   •   seed {:016x}",
                        candidate.name,
                        candidate.best_mean_squared_error,
                        candidate.initial_mean_squared_error,
                        candidate.dense_f32_payload_bytes,
                        candidate.best_seed
                    ));
                }
            }
            if ui.add_enabled(has_model, egui::Button::new("Run manifest-entry scheme comparison (up to 8 entries, 32 candidates)")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    let manifest = model.procedural_manifest();
                    let mut reports = Vec::new();
                    let mut errors = Vec::new();
                    for entry in manifest.entries.iter().take(8) {
                        match training::compare_model_manifest_entry_approximation_schemes(
                            &model,
                            &entry.name,
                            32,
                            0x5EED_0000_0000_0001,
                        ) {
                            Ok(report) => reports.push((entry.name.clone(), report)),
                            Err(error) => errors.push(format!("{}: {error}", entry.name)),
                        }
                    }
                    self.model_manifest_entry_scheme_comparison_reports = reports;
                    if errors.is_empty() {
                        self.core_status = "Manifest-entry scheme comparison complete (read-only diagnostic).".to_string();
                    } else {
                        self.core_status = format!("Manifest-entry comparison completed with errors: {}", errors.join(" | "));
                    }
                }
            }
            if !self.model_manifest_entry_scheme_comparison_reports.is_empty() {
                ui.separator();
                ui.monospace("Model manifest-entry scheme comparisons (real model-shaped targets):");
                for (name, report) in &self.model_manifest_entry_scheme_comparison_reports {
                    ui.monospace(format!(
                        "  {name} ({}×{}, {} candidates):",
                        report.input_width, report.output_width, report.candidates_per_scheme
                    ));
                    for candidate in &report.reports {
                        ui.monospace(format!(
                            "    {}: best MSE {:.6}   •   dense {} B   •   seed {} B",
                            candidate.name,
                            candidate.best_mean_squared_error,
                            candidate.dense_f32_payload_bytes,
                            candidate.seed_payload_bytes
                        ));
                    }
                }
            }
            if ui.add_enabled(has_model, egui::Button::new("Run projection row-block benchmark (recurrent model)")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    match training::benchmark_projection_basis_row_block(&model, 8) {
                        Ok(report) => {
                            self.model_projection_row_block_benchmark_report = Some(report);
                            self.core_status = "Projection row-block benchmark complete (read-only diagnostic).".to_string();
                        }
                        Err(error) => {
                            self.core_status = format!("Projection row-block benchmark failed: {error}");
                        }
                    }
                }
            }
            if let Some(report) = &self.model_projection_row_block_benchmark_report {
                ui.separator();
                ui.monospace(format!(
                    "Projection row-block: hidden {} × rank {}   •   row block {}   •   transient {} B   •   dense {} B   •   max diff {:.6}",
                    report.hidden_dim,
                    report.rank,
                    report.row_block,
                    report.row_block_payload_bytes,
                    report.dense_projection_f32_payload_bytes,
                    report.max_difference
                ));
                ui.monospace(format!(
                    "Timing (1 pass): on-the-fly {:.3} ms   •   row-block {:.3} ms",
                    report.on_the_fly_elapsed.as_secs_f64() * 1000.0,
                    report.row_block_elapsed.as_secs_f64() * 1000.0
                ));
            }
            if ui.add_enabled(has_model, egui::Button::new("Run recurrent projection-row-block readout benchmark")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    match training::benchmark_recurrent_projection_row_block_readout(&model, 8, 16) {
                        Ok(report) => {
                            self.model_recurrent_projection_row_block_readout_benchmark_report = Some(report);
                            self.core_status = "Recurrent projection-row-block readout benchmark complete (read-only diagnostic).".to_string();
                        }
                        Err(error) => {
                            self.core_status = format!("Recurrent projection-row-block readout benchmark failed: {error}");
                        }
                    }
                }
            }
            if let Some(report) = &self.model_recurrent_projection_row_block_readout_benchmark_report {
                ui.separator();
                ui.monospace(format!(
                    "Recurrent projection row-block readout: hidden {} × rank {}   •   contexts {}   •   row block {}   •   transient {} B   •   dense {} B   •   max prob diff {:.6}",
                    report.hidden_dim,
                    report.rank,
                    report.context_buckets_evaluated,
                    report.row_block,
                    report.row_block_payload_bytes,
                    report.dense_projection_f32_payload_bytes,
                    report.max_probability_difference
                ));
                ui.monospace(format!(
                    "Timing: on-the-fly {:.3} ms   •   row-block {:.3} ms",
                    report.on_the_fly_elapsed.as_secs_f64() * 1000.0,
                    report.row_block_elapsed.as_secs_f64() * 1000.0
                ));
            }
            let has_recurrent_model = self.trained_model.as_ref().is_some_and(|model| model.recurrent.is_some());
            if ui.add_enabled(has_recurrent_model, egui::Button::new("Run recurrent projection-row-block generation benchmark")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    match training::benchmark_recurrent_projection_row_block_generation(&model, "the ", 16, 1.0, 42, 8) {
                        Ok(report) => {
                            self.model_recurrent_projection_row_block_generation_benchmark_report = Some(report);
                            self.core_status = "Recurrent projection-row-block generation benchmark complete (read-only diagnostic).".to_string();
                        }
                        Err(error) => {
                            self.core_status = format!("Recurrent projection-row-block generation benchmark failed: {error}");
                        }
                    }
                }
            }
            if let Some(report) = &self.model_recurrent_projection_row_block_generation_benchmark_report {
                ui.separator();
                ui.monospace(format!(
                    "Recurrent projection row-block generation: hidden {} × rank {}   •   row block {}   •   chars {}   •   matches {}   •   transient {} B   •   dense {} B",
                    report.hidden_dim,
                    report.rank,
                    report.row_block,
                    report.max_characters,
                    report.output_matches,
                    report.row_block_payload_bytes,
                    report.dense_projection_f32_payload_bytes
                ));
                ui.monospace(format!(
                    "Timing: standard {:.3} ms   •   row-block {:.3} ms",
                    report.on_the_fly_elapsed.as_secs_f64() * 1000.0,
                    report.row_block_elapsed.as_secs_f64() * 1000.0
                ));
            }
            if ui.add_enabled(has_model, egui::Button::new("Run readout row-block generation benchmark (non-recurrent)")).clicked() {
                if let Some(model) = self.trained_model.clone() {
                    match training::benchmark_readout_row_block_generation(&model, "the ", 32, 1.0, 42, 4) {
                        Ok(report) => {
                            self.readout_row_block_generation_benchmark_report = Some(report);
                            self.core_status = "Readout row-block generation benchmark complete (read-only diagnostic).".to_string();
                        }
                        Err(error) => {
                            self.core_status = format!("Readout row-block generation benchmark failed: {error}");
                        }
                    }
                }
            }
            if let Some(report) = &self.readout_row_block_generation_benchmark_report {
                ui.separator();
                ui.monospace(format!(
                    "Readout row-block generation: row block {}   •   chars {}   •   matches {}   •   transient {} B   •   dense {} B",
                    report.row_block,
                    report.max_characters,
                    report.output_matches,
                    report.row_block_payload_bytes,
                    report.dense_basis_f32_payload_bytes
                ));
                ui.monospace(format!(
                    "Timing: default {:.3} ms   •   row-block {:.3} ms",
                    report.default_elapsed.as_secs_f64() * 1000.0,
                    report.row_block_elapsed.as_secs_f64() * 1000.0
                ));
            }
        });
        ui.add_space(8.0);
        ui.label(&self.core_status);
        ui.collapsing("Why this is not literally zero memory", |ui| {
            ui.label("Even when weights are regenerated or streamed, active vectors, hidden state, prompts, buffers, runtime code, and the OS consume memory. File-backed mmap removes explicit copies in some paths but does not make file pages physically free; operating systems use a page cache. Seed generation and I/O may be slower than optimized cached weights.");
            ui.label("Next research milestone: scale beyond the tiny character model and evaluate a reproducible language model; compare held-out quality, true peak memory, energy, and throughput across generated, packed, and streamed weights before making any zero-RAM claim.");
        });
    }

    fn render_architecture_lab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Architecture map · all ideas from the shared chat");
        ui.label("The procedural seed-generated structure remains the primary goal. This map adds runnable software-scale demonstrations for adjacent ideas and marks hardware-only routes honestly.");
        ui.hyperlink_to(
            "Original AI Mode conversation",
            "https://share.google/aimode/UMPbNDmuH5q3nv82D",
        );
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("Prior art: related, but not the same claim");
            ui.label("Seed-based procedural weight generation has precedent. SeedLM is post-training compression: it reconstructs blocks of an already-trained LLM from optimized pseudo-random basis seeds plus stored coefficients. HyperNetworks are trained generator networks that produce another model's weights. Neither establishes useful language capability from a few arbitrary seeds alone or zero physical memory.");
            ui.hyperlink_to("SeedLM paper", "https://arxiv.org/html/2410.10714v1");
            ui.hyperlink_to("Google Research · HyperNetworks", "https://research.google/pubs/hypernetworks-2/");
            ui.small("The project's three-seed XOR search is only a toy reference; these papers are related research, not validation of this implementation.");
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("1-bit / ternary LLMs (BitNet b1.58)");
            ui.label("Ternary weights {-1, 0, +1} have an information lower bound of log2(3) ≈ 1.585 bits/weight. The central lab packs five toy trits per byte (1.6 bits/weight), but this is not a trained BitNet model; BitNet-style language capability requires learning useful weights, not just encoding random ones.");
            ui.hyperlink_to("Read the BitNet b1.58 paper", "https://arxiv.org/abs/2402.17764");
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Hyperdimensional / vector-symbolic computing");
            ui.label("The demo binds sensor roles and values with XOR, bundles 10,000-bit vectors, and classifies a tiny finite sensor-state task by Hamming distance. This explores the chat's symbolic-vector idea; it is not a general text generator.");
            if ui.add_enabled(!self.hyperdimensional_running, egui::Button::new(if self.hyperdimensional_running { "Running…" } else { "Run 10,000-bit sensor demo" })).clicked() {
                self.spawn_hyperdimensional_demo();
            }
            if let Some(report) = &self.hyperdimensional_report {
                ui.monospace(format!("{} dimensions = {} bytes/vector   •   Two class prototypes: {} bytes", report.dimensions_bits, report.vector_bytes, report.class_prototype_bytes));
                ui.monospace(format!("Held-out toy accuracy: {:.1}%   •   {} training states / {} test states", report.accuracy_percent, report.training_examples, report.test_examples));
            }
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Lookup-table neural blocks");
            ui.label("For a small, fully enumerable 8-bit input block, precompute the threshold function and compare lookup with direct popcount math. The table grows exponentially with input width, so it is only a candidate for small blocks.");
            if ui.add_enabled(!self.lookup_running, egui::Button::new(if self.lookup_running { "Running…" } else { "Run finite-domain LUT demo" })).clicked() {
                self.spawn_lookup_demo();
            }
            if let Some(report) = &self.lookup_report {
                ui.monospace(format!("{}-bit input domain: {} states   •   Table: {} bytes   •   Exhaustive mismatches: {}", report.input_bits, report.domain_states, report.table_bytes, report.exhaustive_mismatches));
                ui.monospace(format!("{} queries: lookup {:.3} ms   •   compute {:.3} ms (host-specific)", report.query_count, report.lookup_elapsed.as_secs_f64() * 1000.0, report.compute_elapsed.as_secs_f64() * 1000.0));
            }
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Event-driven spiking neural networks");
            ui.label("A sparse synthetic sensor network compares a dense synapse scan with an event-driven adjacency path and checks that spike traces match. This is a software toy, not a microcontroller audio/vision benchmark.");
            if ui.add_enabled(!self.spiking_running, egui::Button::new(if self.spiking_running { "Running…" } else { "Run sparse spiking demo" })).clicked() {
                self.spawn_spiking_demo();
            }
            if let Some(report) = &self.spiking_report {
                ui.monospace(format!("{} ticks · {} inputs · {} neurons   •   {} active events   •   {} sparse synapses", report.ticks, report.input_channels, report.neurons, report.active_input_events, report.sparse_synapses));
                ui.monospace(format!("Dense slots: {}   •   Event updates: {}   •   Spikes: {}   •   Trace match: {}   •   Logical state: {} B", report.dense_synapse_slots, report.event_driven_updates, report.output_spikes, report.traces_match, report.logical_state_bytes));
                ui.monospace(format!("Dense {:.3} ms   •   Event-driven {:.3} ms (host-specific)", report.dense_elapsed.as_secs_f64() * 1000.0, report.event_elapsed.as_secs_f64() * 1000.0));
                ui.small("The logical state count excludes weights, heap/allocator overhead, firmware, and all other SRAM use. Porting and measuring on a microcontroller is still future work.");
            }
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Persistent local corpus retrieval");
            ui.label("The Assistant can build a bounded, checksummed disk index from a user-selected local text/code/documentation corpus, then perform exact 2–4-token lookups with source paths, byte offsets, and snippets. It is not an Infini-gram-scale suffix-array engine.");
            if let Some(report) = &self.context_corpus_build_report {
                ui.monospace(format!(
                    "{} source file(s) · {} records · {} bytes · {}{}",
                    report.source_count,
                    report.record_count,
                    report.index_bytes,
                    report.index_path.display(),
                    if report.truncated { " · bounded/truncated" } else { "" }
                ));
            }
            ui.small("Indexing and exact phrase search are available in the Assistant tab. Results are optional prompt context; the procedural model remains standalone and no external backend or model weights are used.");
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Disk-offloaded Micro-MoE concept");
            ui.label("The demo routes two toy requests and reads one packed ternary expert at a time from a temporary file. The router and experts are fixed synthetic data; this is not a trained MoE, asynchronous prefetch, DMA, or GPUDirect Storage.");
            if ui.add_enabled(!self.micro_moe_running, egui::Button::new(if self.micro_moe_running { "Running…" } else { "Run CPU disk-expert demo" })).clicked() {
                self.spawn_micro_moe_demo();
            }
            if let Some(report) = &self.micro_moe_report {
                ui.monospace(format!("{} toy experts   •   {} requests   •   selected {:?}   •   {} B/expert / {} B file   •   max app expert buffer {} B", report.expert_count, report.requests, report.selected_experts, report.bytes_per_expert, report.total_expert_file_bytes, report.max_application_expert_buffer_bytes));
                ui.monospace(format!("Output parity delta: {:.6}   •   {:.3} ms on this host", report.max_output_difference, report.elapsed.as_secs_f64() * 1000.0));
            }
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Cellular-automaton reservoir + learned readout");
            ui.label("A fixed 64-cell Rule 110 transform feeds a perceptron readout trained on synthetic four-bit parity examples, with a separate held-out split.");
            if ui.add_enabled(!self.reservoir_running, egui::Button::new(if self.reservoir_running { "Running…" } else { "Run Rule 110 reservoir demo" })).clicked() {
                self.spawn_reservoir_demo();
            }
            if let Some(report) = &self.reservoir_report {
                ui.monospace(format!("Rule {} · {} cells · {} readout params   •   {} train / {} held-out   •   train {:.1}% / test {:.1}%   •   {} unique states", report.rule, report.cells, report.readout_parameter_count, report.training_examples, report.test_examples, report.train_accuracy_percent, report.test_accuracy_percent, report.unique_reservoir_states));
                ui.small("Finite synthetic parity task only; not a language model or reservoir-computing performance result.");
            }
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Storage streaming, mmap, and GPUDirect Storage");
            ui.label("The procedural-core tab demonstrates bounded disk reads with one-layer read-ahead. File-backed mmap still relies on OS-managed virtual memory and file pages; it is not a promise of zero physical RAM.");
            ui.label("GPUDirect Storage is a supported-hardware DMA path between storage and GPU memory, not a way to keep a whole model in L1/L2. It needs a compatible NVIDIA platform and GPU-centric pipeline; this prototype does not assume such a backend.");
            ui.hyperlink_to("NVIDIA GPUDirect Storage overview", "https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html");
            ui.hyperlink_to("Linux kernel page-cache overview", "https://docs.kernel.org/admin-guide/mm/concepts.html#page-cache");
        });
        ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Compute-in-memory: ReRAM / MRAM");
            ui.label("The chat's low-latency PIM route belongs on the research map, but resistance-state matrix multiplication requires specialized non-volatile-memory hardware and device-level support. This software project cannot claim or simulate that hardware advantage.");
        });
        ui.add_space(8.0);
        ui.collapsing("Trade-off map from the original pitch", |ui| {
            egui::Grid::new("architecture-tradeoffs")
                .striped(true)
                .show(ui, |ui| {
                    ui.strong("Approach");
                    ui.strong("Best-fit task");
                    ui.strong("Status here / primary catch");
                    ui.end_row();
                    ui.label("Ternary / BitNet");
                    ui.label("Local text generation");
                    ui.label("Toy packing measured; learned LLM needs training");
                    ui.end_row();
                    ui.label("Seed-generated weights");
                    ui.label("Research into compact parameterization");
                    ui.label("Central experiment; no language capability yet");
                    ui.end_row();
                    ui.label("Storage streaming");
                    ui.label("Models larger than fast memory");
                    ui.label("Bounded read-ahead demo; I/O and page cache remain");
                    ui.end_row();
                    ui.label("HDC / VSA");
                    ui.label("Sensors, robotics, anomaly detection");
                    ui.label("Finite synthetic sensor demo; generative tasks are hard");
                    ui.end_row();
                    ui.label("Lookup tables");
                    ui.label("Small finite blocks");
                    ui.label("8-bit function demo; table size grows as 2^input");
                    ui.end_row();
                    ui.label("Spiking networks");
                    ui.label("Sparse event-driven audio/vision");
                    ui.label("Toy event simulation; MCU not measured");
                    ui.end_row();
                    ui.label("ReRAM / MRAM PIM");
                    ui.label("Always-on IoT / wearables");
                    ui.label("Hardware roadmap only; requires specialized silicon");
                    ui.end_row();
                });
        });
        ui.collapsing("Remaining systems from the full shared conversation · roadmap", |ui| {
ui.label("Chimera is the cooperating recurrence stack inside the Procedurally Generated Seed AI, not a separate model. The editable starter is State Matrix → LIV → project-defined TTT-E2E Hidden State → SuLoRA → ROSA recurrence → Gated DeltaNet; SuLoRA follows the third block, and later recurrence layers consume its residual. State Matrix is a project-defined matrix-valued recurrence inspired at a high level by Mamba 1/2/3; it is not a Mamba model and does not claim equation parity. The GUI Hidden State rate initializes a bounded trainable effective rate included in full-stack support/query updates and outer meta-learning. ROSA uses a bounded hard suffix-automaton route and trainable binary embeddings; CPU BPTT applies its counterfactual input-gradient estimator, while support/query meta-learning differentiates the embeddings and treats hard routes as locally constant. RWKV-7/8 are high-level inspiration only; neither is a selectable standalone layer. This is not canonical/full TTT-E2E or complete Chimera. Checkpoint schema v32 stores the current State Matrix architecture, optional BPE tokenization metadata, and opt-in seed-regenerated tanh-RNN projections. Dense tanh-RNN storage remains the default; this does not change the Chimera layer composition. GPU inference/training is not included.");
ui.label("Seed adaptation: the Training Studio compares fixed-seed coefficient SGD with SPSA-style projected seed-bit perturbations and evolutionary seed mutations on the same bounded corpus objective. A chronological 70/15/15 split uses the middle validation slice for search and evaluates finalists on the final slice only after search. Reading those final scores to choose a method or tune later runs can still overfit the fixed holdout. This is an exploratory proxy, not full-parameter MeZO or a proven training recipe. The legacy seeded multi-branch adapter remains available separately from source-faithful MoSLoRA, whose learned rank-by-rank W mixes the A/B low-rank subspaces. The separate XOR seed search is still only a toy.");
ui.label("Memory and tools: workspace refresh persists a bounded generated file map and Rust AST symbol index; a separate user-edited `.localloop/assistant_notes.md` stores bounded project decisions and facts, is available in the GUI/MCP, and is included with local context. Python and JavaScript/TypeScript remain clearly labeled line-based heuristics. Full Rust name resolution, macro expansion, Python/JS/TS ASTs, LSP/CLM indexing, broad language support, and constrained tool-call grammar remain roadmap items. Workspace reads reject symlinks everywhere and hidden/credential-like path names except for the two exact local context files; those files must still be regular files. Project retrieval remains lexical, and fixed MCP tools do not execute arbitrary commands.");
	ui.label("Feedback loop: the Assistant has one-shot Bubblewrap-isolated Cargo/Rust, TypeScript, and local static-page browser QA on a disposable copy, with optional draft-on-copy testing and captured diagnostics. Patch application to the selected project still requires confirmation. Screenshot/visual comparison, automatic compiler-feedback retries, and broader compiler/language coverage remain roadmap items.");
            ui.label("The Assistant can combine selected local image, audio, and video files in image → audio → video order. Bounded FFmpeg/FFprobe decoding converts audio to 16 kHz mono chunks and samples up to eight 192×192 video frames, with embedded video audio when present. Fixed seed-derived frontends feed identity-start, checkpointed per-modality affine projectors; paired media/text training updates only supported modalities in Training Studio. Neither path demonstrates OCR, speech recognition, or semantic media understanding. DOM/accessibility fusion remains roadmap; Gemma 4 12B informed the shared-space pattern only, with no weights or external model backend.");
            ui.label("Agent swarm: architect/worker/research/browser-QA/critic roles, shared context, AST edit locks, and speculative parallel candidates are not implemented; any agent-count or speed estimates in the chat are unverified.");
ui.label("Training Studio: bounded 1 MiB local file/folder intake, hashed-context training, and staged 70/15/15 training with manual CPU BPTT and selected hardware-GPU helper paths. The editable tanh-RNN, State Matrix, LIV, TTT-E2E Hidden State, Gated DeltaNet, and ROSA recurrence blocks remain available. SuLoRA may be inserted into the ordered stack; supported adapters remain available. Fresh sessions select State Matrix → LIV → TTT-E2E Hidden State → SuLoRA → ROSA → Gated DeltaNet → seeded readout. State Matrix is a project-defined matrix-valued recurrence inspired by Mamba 1/2/3, not a Mamba model. The GUI Hidden State rate is an initialization value; its bounded effective rate is trainable in ordinary CPU BPTT and full-stack support/query meta-learning. The bounded support/query method is distinct from the Hidden State recurrence. Checkpoint schema v32 stores the current architecture and State Matrix payload, optional BPE metadata, and the opt-in compact tanh-RNN projection mode. Dense weights remain the default; other Chimera layers and adapters are unchanged. GPU inference uses selected kernels when available. Training GPU work is limited to output-head d(logits) and prepared-gradient optimizer helpers; remaining backprop stays CPU. This host's llvmpipe is software execution, not RTX 3070 validation. Coordinated streaming generation is not included.");
        });
        ui.colored_label(egui::Color32::from_rgb(244, 190, 90), "The original chat's broad speed and memory estimates are not benchmarks for this project. Measure model quality, RAM/VRAM, latency, and storage traffic before making performance claims.");
    }

    fn render_workspace_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Project context");
        ui.label("Choose a local folder. Refresh writes a bounded file map, selected entry points, and code symbols to `.localloop/project_state.md`. Rust uses syntax-tree parsing for nested modules, structs, traits, functions, impl/trait members, identifier spans, and approximate name-matched path references. Python and JavaScript/TypeScript remain line-based heuristics. The scan is limited to 128 source files, 2 MiB total and 64 KiB per file; it keeps up to 400 definitions and 8,000 Rust path references, with a 4 KiB symbol-map cap. Hidden and common credential, token, and private-key paths are excluded. References are not compiler-resolved; this is not full AST language coverage, CLM or LSP analysis.");
        ui.horizontal(|ui| {
            ui.label("Workspace");
            let response = ui.add_enabled(
                !self.assistant_busy(),
                egui::TextEdit::singleline(&mut self.project_root)
                    .hint_text("/path/to/your/project")
                    .desired_width(520.0),
            );
            if response.changed() {
                self.sandbox_report = None;
                self.sandbox_status =
                    "Workspace path changed; run a new sandbox check for this folder.".to_string();
                self.project_notes_status = if self.project_notes_dirty {
                    "Workspace path changed while notes have unsaved edits; discard them before loading another project's notes.".into()
                } else {
                    "Workspace path changed; load saved notes for the selected project before editing.".into()
                };
            }
            if ui.button("Refresh context").clicked() {
                self.spawn_context_refresh();
            }
        });
        ui.label(&self.index_status);
        if self.project_files > 0 {
            ui.small(format!("{} text files indexed. Skips .git, build outputs, dependency trees, symlinks, binary files, and oversized files.", self.project_files));
        }
        let selected_root = workspace::canonical_root(self.project_root.trim()).ok();
        let notes_busy = self.assistant_busy();
        ui.group(|ui| {
            ui.heading("User-maintained project notes");
            ui.label(format!(
                "Save external facts, decisions, and task-specific constraints separately from the generated file map. Notes live only in `{}` and are included in assistant context when project context is enabled (maximum {} bytes).",
                workspace::PROJECT_NOTES_PATH,
                workspace::MAX_PROJECT_NOTES_BYTES
            ));
            let notes_match_selected_root = selected_root
                .as_ref()
                .is_some_and(|root| self.project_notes_root.as_ref() == Some(root));
            if notes_match_selected_root {
                let response = ui.add_enabled(
                    !notes_busy,
                    egui::TextEdit::multiline(&mut self.project_notes)
                        .desired_rows(5)
                        .code_editor()
                        .desired_width(f32::INFINITY)
                        .hint_text("User-maintained facts or decisions for this project…"),
                );
                if response.changed() {
                    self.project_notes_dirty = true;
                    self.project_notes_status =
                        "Unsaved note edits. Save before generating with project context.".into();
                }
            } else {
                ui.small("Load saved notes for the selected project before viewing or editing them. Notes cannot be saved into a different project.");
            }
            ui.horizontal_wrapped(|ui| {
                let can_load = !notes_busy && !self.project_notes_dirty;
                if ui
                    .add_enabled(can_load && selected_root.is_some(), egui::Button::new("Load saved notes"))
                    .clicked()
                {
                    if let Some(root) = selected_root.as_deref() {
                        self.load_project_notes(root);
                    }
                }
                let can_save = !notes_busy
                    && notes_match_selected_root
                    && self.project_notes_dirty;
                if ui
                    .add_enabled(can_save, egui::Button::new("Save notes"))
                    .clicked()
                {
                    if let Some(root) = selected_root.as_deref() {
                        self.save_project_notes(root);
                    }
                }
                if ui
                    .add_enabled(
                        !notes_busy
                            && notes_match_selected_root
                            && !self.project_notes.is_empty(),
                        egui::Button::new("Clear notes"),
                    )
                    .clicked()
                {
                    self.project_notes.clear();
                    self.project_notes_dirty = true;
                    self.project_notes_status =
                        "Notes cleared in the editor; save to persist the empty file.".into();
                }
                if ui
                    .add_enabled(
                        !notes_busy && self.project_notes_dirty,
                        egui::Button::new("Discard unsaved edits"),
                    )
                    .clicked()
                {
                    self.discard_project_notes();
                }
            });
            ui.small(&self.project_notes_status);
        });
        if !self.project_context_preview.is_empty() {
            egui::CollapsingHeader::new("Preview saved project_state.md")
                .default_open(false)
                .show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.project_context_preview)
                            .desired_rows(8)
                            .code_editor()
                            .interactive(false),
                    );
                });
        }
    }

    fn render_model_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Procedural seed model · harness engine");
        ui.label("This same trained procedural model powers both coding drafts and general Q&A. No separate model backend is configured in the current build.");
        let busy = self.assistant_busy();
        if let Some(model) = &self.trained_model {
            ui.monospace(format!(
                "Ready · {} · seed {:016x} · {} symbols · {} learned scalars",
                model.architecture_label(),
                model.seed,
                model.vocabulary.len(),
                model.parameter_count()
            ));
        } else {
            ui.colored_label(
                egui::Color32::from_rgb(244, 190, 90),
                "No model loaded. Train a corpus model or load its checkpoint in Training Studio before using the harness.",
            );
            if ui
                .add_enabled(!busy, egui::Button::new("Open Training Studio"))
                .clicked()
            {
                self.main_tab = MainTab::TrainingStudio;
            }
        }
        ui.add_enabled_ui(!busy, |ui| {
            ui.add(
                egui::Slider::new(&mut self.output_character_limit, 1..=512)
                    .text("Maximum generated characters"),
            );
        });
        ui.small("Current inference samples from the trained procedural model and conditions on its bounded context: character models use at most 1–8 characters, while BPE checkpoints use token IDs. It is a wiring prototype, not yet reliable for coding or general answers.");
    }

    #[cfg(not(target_os = "android"))]
    fn render_gguf_browser(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.heading("GGUF model browser · Gemma 4 + small Qwen 3.5");
            ui.label("Select a local GGUF or scan a folder; files stay in place. Exact-artifact status separates llama.cpp load, Pseudo-AI-first escalation, and structural Chimera fusion. Semantic alignment remains blocked: tuning-fit metrics are not semantic verification. Native GGUF layers stay active; this path is text-only.");
            ui.horizontal_wrapped(|ui| {
                if ui.button("Choose GGUF file…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("GGUF model", &["gguf"])
                        .pick_file()
                    {
                        let folder = path.parent().map(PathBuf::from);
                        self.gguf_model_path = path.to_string_lossy().into_owned();
                        self.gguf_runtime = None;
                        if let Some(folder) = folder {
                            self.spawn_gguf_scan(folder);
                        }
                    }
                }
                if ui.button("Scan model folder…").clicked() {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        self.spawn_gguf_scan(folder);
                    }
                }
                egui::ComboBox::from_id_salt("gguf-device")
                    .selected_text(match self.gguf_device {
                        gguf_runtime::GgufDevice::Auto => "Device: Auto",
                        gguf_runtime::GgufDevice::Cpu => "Device: CPU",
                        gguf_runtime::GgufDevice::Gpu => "Device: GPU",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.gguf_device, gguf_runtime::GgufDevice::Auto, "Auto");
                        ui.selectable_value(&mut self.gguf_device, gguf_runtime::GgufDevice::Cpu, "CPU");
                        ui.selectable_value(&mut self.gguf_device, gguf_runtime::GgufDevice::Gpu, "GPU");
                    });
            });
            let context_cap = self
                .gguf_runtime
                .as_ref()
                .map(|runtime| runtime.max_context_tokens())
                .unwrap_or(4_096)
                .clamp(256, 32_768);
            self.gguf_context_limit = self.gguf_context_limit.clamp(256, context_cap);
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled_ui(!self.gguf_output_unlimited, |ui| {
                    ui.add(
                        egui::Slider::new(&mut self.gguf_output_token_limit, 1..=4_096)
                            .text("Output token cap"),
                    );
                });
                ui.checkbox(&mut self.gguf_output_unlimited, "Unlimited (stop at model EOG)");
            });
            ui.add(
                egui::Slider::new(&mut self.gguf_context_limit, 256..=context_cap)
                    .text("Requested context window"),
            );
            ui.small(format!(
                "Extended rolling context keeps a practical 25% overlap (32–128 tokens) when the window fills. The loaded model/runtime caps the effective window at {context_cap} tokens."
            ));
            let files = self.gguf_local_models.clone();
            if !files.is_empty() {
                ui.label("Local GGUF files");
                egui::ScrollArea::vertical().max_height(170.0).show(ui, |ui| {
                    for file in files {
                        let path = file.path.to_string_lossy().into_owned();
                        let label = format!("{} · {} · {:.2} GiB", file.file_name, file.family, file.size_bytes as f64 / 1_073_741_824.0);
                        if ui.selectable_label(self.gguf_model_path == path, label).clicked() {
                            self.gguf_model_path = path;
                            self.gguf_runtime = None;
                        }
                        ui.small(format!(
                            "Source: {} · quantization: {} · {}",
                            file.source,
                            file.quantization.as_deref().unwrap_or("unknown from filename"),
                            file.artifact_verification
                        ));
                        let native_status = if self
                            .gguf_runtime
                            .as_ref()
                            .is_some_and(|runtime| runtime.model_path() == file.path)
                        {
                            format!("llama.cpp native load: verified · {}", self.gguf_runtime.as_ref().map(|runtime| runtime.device_status()).unwrap_or_default())
                        } else {
                            format!("llama.cpp native load: {}", file.runtime_status)
                        };
                        ui.small(native_status);
                        ui.small("Routing: Pseudo-AI is tried first; GGUF is escalation-only in the combined route.");
                        if self.gguf_last_verified_path.as_ref() == Some(&file.path) {
                            ui.small("Chimera: exact-file structural token coverage/fusion verified; semantic alignment BLOCKED (tuning-fit only, no independent semantic evidence).");
                        } else {
                            ui.small(format!("Chimera: {}", file.chimera_status));
                        }
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.gguf_model_path)
                        .desired_width(f32::INFINITY)
                        .hint_text("Full path to a local .gguf file"),
                );
                if ui.add_enabled(!self.gguf_model_path.trim().is_empty(), egui::Button::new("Load selected model"))
                    .clicked()
                {
                    self.spawn_gguf_load();
                }
            });
            ui.small(&self.gguf_status);
            egui::CollapsingHeader::new("Curated Gemma 4 and Qwen 3.5 sources")
                .default_open(false)
                .show(ui, |ui| {
                    for model in gguf_runtime::CURATED_MODELS {
                        ui.horizontal_wrapped(|ui| {
                            ui.hyperlink_to(model.name, model.repository_url);
                            ui.label(format!("{} · {} · {}", model.parameters, model.recommended_quant, model.support_note));
                        });
                        ui.small("Source: Unsloth GGUF repository · repository listing only; exact file and quantization still require load/inference checks.");
                        ui.small(model.chimera_status);
                    }
                    ui.small("Qwen variants 20B and above are excluded. llama.cpp load/inference verification and exact-file Chimera mapping/fusion are tracked separately; native attention/recurrence remain active.");
                });
        });
    }

    /// One slot inside the composer's Attach menu: file picker (desktop)
    /// plus the paste-a-path field, so both routes stay in the chatbar.
    fn render_composer_attachment_menu_row(
        &mut self,
        ui: &mut egui::Ui,
        media: ConditioningMedia,
    ) {
        ui.label(format!("{} — {}", media.label(), media.limit_hint()));
        let mut choose_requested = false;
        let mut remove_requested = false;
        ui.horizontal(|ui| {
            #[cfg(not(target_os = "android"))]
            if ui.button("Choose…").clicked() {
                choose_requested = true;
            }
            let (slot, _) = self.composer_attachment_slot(media);
            ui.add(
                egui::TextEdit::singleline(slot)
                    .desired_width(240.0)
                    .hint_text(format!(
                        "Drop a {} file or paste its local path",
                        media.label().to_lowercase()
                    )),
            );
            if !slot.trim().is_empty()
                && ui
                    .button("✕")
                    .on_hover_text(format!(
                        "Remove {} attachment",
                        media.label().to_lowercase()
                    ))
                    .clicked()
            {
                remove_requested = true;
            }
        });
        let (_, status) = self.composer_attachment_slot(media);
        ui.small(status.clone());
        if remove_requested {
            self.remove_composer_attachment(media);
        }
        #[cfg(not(target_os = "android"))]
        if choose_requested {
            ui.close_menu();
            self.choose_composer_attachment(media);
        }
        #[cfg(target_os = "android")]
        let _ = choose_requested;
    }

    fn render_chat_composer(&mut self, ui: &mut egui::Ui) {
        let busy = self.assistant_busy();
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(
                    &mut self.assistant_mode,
                    AssistantMode::GeneralQuestion,
                    "Ask",
                );
                ui.selectable_value(
                    &mut self.assistant_mode,
                    AssistantMode::CodingDiff,
                    "Code",
                );
                if self.assistant_mode == AssistantMode::GeneralQuestion {
                    ui.checkbox(
                        &mut self.include_project_context,
                        "Use project context",
                    );
                } else {
                    ui.small("Project context is required in Code mode");
                }
            });
        });
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(20, 29, 41))
            .show(ui, |ui| {
                // Attachments live in the chatbar: one removable chip per
                // filled slot, above the text input inside the composer.
                let attachments = self.composer_attachments();
                if !attachments.is_empty() {
                    let mut remove_requested = None;
                    ui.horizontal_wrapped(|ui| {
                        for (media, path) in &attachments {
                            egui::Frame::group(ui.style())
                                .fill(egui::Color32::from_rgb(30, 42, 57))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(media.chip_label(path))
                                            .on_hover_text(path);
                                        if ui
                                            .add_enabled(
                                                !busy,
                                                egui::Button::new("✕").small(),
                                            )
                                            .on_hover_text(format!(
                                                "Remove {} attachment",
                                                media.label().to_lowercase()
                                            ))
                                            .clicked()
                                        {
                                            remove_requested = Some(*media);
                                        }
                                    });
                                });
                        }
                    });
                    if let Some(media) = remove_requested {
                        self.remove_composer_attachment(media);
                    }
                    ui.add_space(4.0);
                }
                let input_response = ui
                    .add_enabled_ui(!busy, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut self.task)
                                .desired_rows(3)
                                .hint_text(match self.assistant_mode {
                                    AssistantMode::GeneralQuestion => "Message Synthexis…",
                                    AssistantMode::CodingDiff => {
                                        "Describe a small change; include relevant files or constraints…"
                                    }
                                })
                                .desired_width(f32::INFINITY),
                        )
                    })
                    .inner;
                let send_shortcut = input_response.has_focus()
                    && ui.input(|input| input.modifiers.ctrl && input.key_pressed(egui::Key::Enter));
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!busy, |ui| {
                        let attachment_count = self.composer_attachments().len();
                        let attach_label = if attachment_count > 0 {
                            format!("📎 Attach · {attachment_count}")
                        } else {
                            "📎 Attach".to_string()
                        };
                        ui.menu_button(attach_label, |ui| {
                            ui.set_min_width(380.0);
                            ui.label(
                                egui::RichText::new("Attach local media").strong(),
                            );
                            ui.small("One file per slot; multiple slots combine in image → audio → video order, and a video can contain its own audio. Dragging files onto the window also attaches them. Seed-derived projections provide conditioning only, not semantic media understanding; files stay on this device.");
                            for media in ConditioningMedia::ALL {
                                ui.separator();
                                self.render_composer_attachment_menu_row(ui, media);
                            }
                        })
                        .response
                        .on_hover_text("Attach an image, audio, or video file to this message");
                    });
                    ui.small("Enter for a new line · Ctrl+Enter to send");
                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            let send_clicked = ui
                                .add_enabled(
                                    !busy && !self.task.trim().is_empty(),
                                    egui::Button::new(if busy { "Working…" } else { "Send  ↑" }),
                                )
                                .clicked();
                            if !busy && !self.task.trim().is_empty() && (send_clicked || send_shortcut) {
                                self.spawn_generation();
                            }
                        },
                    );
                });
            });
    }

    fn render_assistant_turn(&mut self, ui: &mut egui::Ui, busy: bool) {
        let turns = self
            .active_saved_chat()
            .map(|session| session.turns.clone())
            .unwrap_or_else(|| {
                if self.last_user_message.is_empty() {
                    Vec::new()
                } else {
                    vec![saved_chats::ChatTurn {
                        user: self.last_user_message.clone(),
                        assistant: self.assistant_output.clone(),
                        mode: if self.assistant_mode == AssistantMode::CodingDiff {
                            "code".into()
                        } else {
                            "ask".into()
                        },
                    }]
                }
            });

        if turns.is_empty() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.heading("Start with a question or a small code task");
                ui.label("Choose Ask or Code, type a request below, then send. Workspace context and attachments are optional and stay on this device.");
                ui.small("Chats save locally. Follow-up requests use earlier turns from the selected session as context.");
                if self.assistant_backend == api::BackendMode::PseudoOnly {
                    ui.add_space(4.0);
                    ui.label("Quick local mode is ready for exact built-in/community knowledge; it is not a general text generator. Open Model & runtime above to set up a model for open-ended answers.");
                }
                if !self.assistant_status.is_empty() {
                    ui.small(&self.assistant_status);
                }
            });
            return;
        }

        let latest_index = turns.len() - 1;
        for (index, turn) in turns.iter().enumerate() {
            egui::Frame::group(ui.style())
                .fill(egui::Color32::from_rgb(30, 42, 57))
                .show(ui, |ui| {
                    ui.strong("You");
                    ui.label(&turn.user);
                });

            if index < latest_index {
                egui::Frame::group(ui.style())
                    .fill(egui::Color32::from_rgb(20, 29, 41))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.heading("Assistant");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add_enabled(
                                            !turn.assistant.is_empty(),
                                            egui::Button::new("Copy"),
                                        )
                                        .clicked()
                                    {
                                        ui.ctx().copy_text(turn.assistant.clone());
                                    }
                                },
                            );
                        });
                        ui.label(&turn.assistant);
                    });
                continue;
            }

            egui::Frame::group(ui.style())
                .fill(egui::Color32::from_rgb(20, 29, 41))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Assistant");
                        if busy {
                            ui.spinner();
                        }
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                if ui
                                    .add_enabled(
                                        !busy && !self.assistant_output.is_empty(),
                                        egui::Button::new("Copy"),
                                    )
                                    .clicked()
                                {
                                    ui.ctx().copy_text(self.assistant_output.clone());
                                }
                                if ui
                                    .add_enabled(!busy, egui::Button::new("New chat"))
                                    .clicked()
                                {
                                    self.start_new_saved_chat();
                                }
                            },
                        );
                    });
                    ui.small(&self.assistant_status);

                    let output_rows = self.assistant_output.lines().count().clamp(8, 18);
                    let mut output_editor =
                        egui::TextEdit::multiline(&mut self.assistant_output)
                            .desired_rows(output_rows)
                            .desired_width(f32::INFINITY)
                            .hint_text("The response will appear here…")
                            .lock_focus(true)
                            .interactive(!busy);
                    if self.assistant_mode == AssistantMode::CodingDiff {
                        output_editor = output_editor.code_editor();
                    }
                    if ui.add(output_editor).changed() {
                        self.checked_patch = None;
                        self.sandbox_report = None;
                        self.sandbox_status =
                            "Draft output changed; run a new sandbox check to refresh diagnostics."
                                .to_string();
                        self.save_active_chat_reply();
                    }

                    if self.assistant_mode == AssistantMode::CodingDiff {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add_enabled(
                                    !busy && !self.assistant_output.trim().is_empty(),
                                    egui::Button::new(if self.patch_check_running {
                                        "Checking…"
                                    } else {
                                        "Check patch"
                                    }),
                                )
                                .clicked()
                            {
                                self.check_patch();
                            }
                            let current_root =
                                workspace::canonical_root(self.project_root.trim()).ok();
                            let can_apply = !busy
                                && self.checked_patch.as_ref().is_some_and(|(root, _)| {
                                    current_root.as_ref() == Some(root)
                                });
                            if ui
                                .add_enabled(can_apply, egui::Button::new("Apply checked patch…"))
                                .clicked()
                            {
                                if let Some((root, patch)) = self.checked_patch.clone() {
                                    self.confirmation =
                                        Some(Confirmation::ApplyPatch { root, patch });
                                }
                            }
                        });
                        ui.small(&self.operation_status);
                    }
                });
        }
    }

    fn render_assistant(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Assistant");
            ui.add_enabled_ui(!self.assistant_busy(), |ui| {
                egui::ComboBox::from_id_salt("assistant-backend-toolbar")
                    .selected_text(match self.assistant_backend {
                        api::BackendMode::PseudoOnly => "Quick local",
                        api::BackendMode::Seeded => "Seeded model",
                        api::BackendMode::Gguf => "GGUF model",
                        api::BackendMode::ChimeraPseudoOnly => "Restricted local mode",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.assistant_backend, api::BackendMode::PseudoOnly,
                            "Quick local · no model needed");
                        ui.selectable_value(&mut self.assistant_backend, api::BackendMode::Seeded,
                            "Seeded model · train or load first");
                        #[cfg(not(target_os = "android"))]
                        ui.selectable_value(&mut self.assistant_backend, api::BackendMode::Gguf,
                            "GGUF model · choose a local file");
                    });
            });
            if ui.button(if self.chat_sidebar_open { "Hide chats" } else { "Show chats" }).clicked() {
                self.chat_sidebar_open = !self.chat_sidebar_open;
            }
        });
        ui.label("Local-first bounded research build. Responses may be wrong; project files are never changed without your explicit confirmation.");
        egui::CollapsingHeader::new("Model & runtime")
            .default_open(false)
            .show(ui, |ui| {
                ui.small(match self.assistant_backend {
                    api::BackendMode::PseudoOnly => "Quick local mode uses exact built-in/community knowledge. For open-ended generation, switch to a trained Seeded model or a local GGUF file.",
                    api::BackendMode::Seeded => "Train or load a Seeded model in Training Studio before sending a request.",
                    api::BackendMode::Gguf => "Choose and load a GGUF model below. Model files stay at their current paths.",
                    api::BackendMode::ChimeraPseudoOnly => "This restricted mode is not available in the desktop chat UI.",
                });
                #[cfg(not(target_os = "android"))]
                if self.assistant_backend == api::BackendMode::Gguf {
                    self.render_gguf_browser(ui);
                }
                self.render_model_panel(ui);
            });
        let busy = self.assistant_busy();
        self.render_assistant_turn(ui, busy);
        ui.add_space(8.0);
        if self.assistant_mode == AssistantMode::CodingDiff || self.include_project_context {
            egui::CollapsingHeader::new("Project context & workspace")
                .default_open(self.assistant_mode == AssistantMode::CodingDiff)
                .show(ui, |ui| self.render_workspace_panel(ui));
        }
        egui::CollapsingHeader::new("Local knowledge index · optional")
            .default_open(false)
            .show(ui, |ui| {
                ui.heading("Optional local corpus index");
                ui.label("Build a persistent exact n-gram index from a chosen text/code/documentation source. The corpus stays in place; only a bounded index is written to the destination you choose.");
                ui.checkbox(
                    &mut self.include_local_corpus_index,
                    "Include exact local corpus matches in this assistant's context",
                );
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!busy, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.context_corpus_source)
                                .desired_width(f32::INFINITY)
                                .hint_text("Local text/code/documentation file or folder"),
                        );
                    });
                    if ui.add_enabled(!busy, egui::Button::new("File…")).clicked() {
                        self.choose_context_corpus_file();
                    }
                    if ui.add_enabled(!busy, egui::Button::new("Folder…")).clicked() {
                        self.choose_context_corpus_folder();
                    }
                });
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!busy, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.context_corpus_index_parent)
                                .desired_width(f32::INFINITY)
                                .hint_text("Existing folder where the persistent index will be saved"),
                        );
                    });
                    if ui.add_enabled(!busy, egui::Button::new("Index location…")).clicked() {
                        self.choose_context_corpus_index_parent();
                    }
                });
                if !self.context_corpus_index_parent.trim().is_empty() {
                    ui.small(format!(
                        "Persistent index path: {}/.keimkern-corpus-index",
                        self.context_corpus_index_parent.trim()
                    ));
                }
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            !busy
                                && !self.context_corpus_index_running
                                && !self.context_corpus_source.trim().is_empty()
                                && !self.context_corpus_index_parent.trim().is_empty(),
                            egui::Button::new(if self.context_corpus_index_running {
                                "Building index…"
                            } else {
                                "Build / rebuild index"
                            }),
                        )
                        .clicked()
                    {
                        self.spawn_context_corpus_index_build();
                    }
                    let search_ready = self
                        .context_corpus_index_path()
                        .is_ok_and(|path| path.is_dir());
                    if ui
                        .add_enabled(
                            !busy
                                && !self.context_corpus_search_running
                                && search_ready
                                && !self.task.trim().is_empty(),
                            egui::Button::new(if self.context_corpus_search_running {
                                "Searching…"
                            } else {
                                "Search index for task"
                            }),
                        )
                        .clicked()
                    {
                        self.spawn_context_corpus_search();
                    }
                });
                ui.small(&self.context_corpus_index_status);
                if let Some(report) = &self.context_corpus_search_report {
                    for hit in &report.hits {
                        ui.monospace(format!(
                            "{} @ byte {} · {} `{}`",
                            hit.source_path,
                            hit.byte_offset,
                            if hit.semantic_match {
                                "Random Indexing expansion"
                            } else {
                                "exact phrase"
                            },
                            hit.matched_ngram
                        ));
                        ui.small(&hit.snippet);
                    }
                    if report.hits.is_empty() {
                        ui.small("No exact phrase or corpus-derived Random Indexing alternative matched this query; lexical project retrieval remains separate.");
                    }
                }
                ui.small("Safety bounds: 256 files, 8 MiB/file, 128 MiB total corpus, 500,000 n-gram rows, an 8,192-term / 6 MiB Random Indexing lexicon, and a 256 MiB n-gram index. Hidden files, common build/cache folders, symlinks, system roots, and secret/credential/token-like paths are excluded by default. Exact hits are preferred; semantic expansions are corpus-local co-occurrence clues, not pretrained or general language understanding.");
            });
        if self.assistant_mode == AssistantMode::CodingDiff {
            let current_root = workspace::canonical_root(self.project_root.trim()).ok();
            let manifest_available = current_root.as_ref().is_some_and(|root| {
                let manifest = match self.sandbox_check_kind {
                    sandbox::CheckKind::CargoRust
                    | sandbox::CheckKind::CargoTest
                    | sandbox::CheckKind::CargoClippy => "Cargo.toml",
                    sandbox::CheckKind::TypeScript => "tsconfig.json",
                    sandbox::CheckKind::HeadlessBrowser => {
                        return sandbox::browser_entry_available(root, &self.browser_entry_path)
                    }
                };
                root.join(manifest).is_file()
            });
            let draft_available = !self.sandbox_apply_draft
                || agent::extract_git_diff(&self.assistant_output).is_ok();
            egui::CollapsingHeader::new("Review & test changes")
                .default_open(false)
                .show(ui, |ui| {
                    ui.heading("Isolated sandbox checks");
                    ui.label("Run a compiler check against a bounded disposable copy; the selected project is never changed by this runner.");
                    ui.horizontal_wrapped(|ui| {
                        ui.add_enabled_ui(!busy, |ui| {
                            egui::ComboBox::from_id_salt("sandbox-check-kind")
                                .selected_text(self.sandbox_check_kind.label())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.sandbox_check_kind,
                                        sandbox::CheckKind::CargoRust,
                                        "Cargo / Rust",
                                    );
                                    ui.selectable_value(
                                        &mut self.sandbox_check_kind,
                                        sandbox::CheckKind::CargoTest,
                                        "Cargo tests",
                                    );
                                    ui.selectable_value(
                                        &mut self.sandbox_check_kind,
                                        sandbox::CheckKind::CargoClippy,
                                        "Cargo / Clippy",
                                    );
                                    ui.selectable_value(
                                        &mut self.sandbox_check_kind,
                                        sandbox::CheckKind::TypeScript,
                                        "TypeScript",
                                    );
                                    ui.selectable_value(
                                        &mut self.sandbox_check_kind,
                                        sandbox::CheckKind::HeadlessBrowser,
                                        "Headless browser QA",
                                    );
                                });
                            ui.checkbox(
                                &mut self.sandbox_apply_draft,
                                "Apply generated diff to the disposable copy first",
                            );
                        });
                        let can_run = !busy && manifest_available && draft_available;
                        if ui
                            .add_enabled(
                                can_run,
                                egui::Button::new(if self.sandbox_check_running {
                                    "Checking…"
                                } else if self.sandbox_apply_draft {
                                    "Check draft in isolated copy"
                                } else {
                                    "Check workspace copy"
                                }),
                            )
                            .clicked()
                        {
                            self.spawn_sandbox_check();
                        }
                        });
                        if self.sandbox_check_kind == sandbox::CheckKind::HeadlessBrowser {
                            ui.horizontal(|ui| {
                                ui.label("Local HTML entry");
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.browser_entry_path)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("index.html or dist/index.html"),
                                );
                            });
                            ui.small("Relative .html/.htm file only; Chromium opens the disposable copy with networking disabled. Existing root dist/build output is copied within the same project size limits.");
                        }
                        if !manifest_available {
                            ui.small(match self.sandbox_check_kind {
                            sandbox::CheckKind::CargoRust
                            | sandbox::CheckKind::CargoTest
                            | sandbox::CheckKind::CargoClippy => {
                                "Choose a project containing Cargo.toml to run Cargo / Rust checks."
                            }
                                sandbox::CheckKind::TypeScript => {
                                    "Choose a project containing tsconfig.json to run TypeScript checks."
                                }
                                sandbox::CheckKind::HeadlessBrowser => {
                                    "Choose an existing relative .html/.htm file inside the selected project; symlinks and path traversal are rejected."
                                }
                            });
                        }
                    if self.sandbox_apply_draft && !draft_available {
                        ui.small("The current output does not contain a valid Git diff; no patch will be applied.");
                    }
                    ui.small("Bubblewrap is required; checks fail closed if isolation is unavailable. Networking is disabled, the host filesystem is read-only, the home directory is hidden, and only the temporary project copy is writable. Browser QA also requires Chromium/Chrome and Python 3 with Playwright inside this namespace; no evidence is created unless the browser completes its authenticated page probe.");
                    ui.label(&self.sandbox_status);
                    if let Some(report) = self.sandbox_report.as_mut() {
                        ui.small(&report.command_summary);
                        if report.output_truncated {
                            ui.colored_label(
                                egui::Color32::YELLOW,
                                "Output reached the per-stream capture limit and was truncated.",
                            );
                        }
                        ui.collapsing("stdout", |ui| {
                            if report.stdout.is_empty() {
                                ui.small("(no stdout)");
                            } else {
                                ui.add(
                                    egui::TextEdit::multiline(&mut report.stdout)
                                        .desired_rows(5)
                                        .code_editor()
                                        .desired_width(f32::INFINITY)
                                        .interactive(false),
                                );
                            }
                        });
                        ui.collapsing("stderr / diagnostics", |ui| {
                            if report.stderr.is_empty() {
                                ui.small("(no stderr)");
                            } else {
                                ui.add(
                                    egui::TextEdit::multiline(&mut report.stderr)
                                        .desired_rows(7)
                                        .code_editor()
                                        .desired_width(f32::INFINITY)
                                        .interactive(false),
                                );
                            }
                        });
                    }
                });
        }
        egui::CollapsingHeader::new("Verified idle Auto-Learn")
            .default_open(false)
            .show(ui, |ui| {
                ui.heading("Verified idle Auto-Learn");
                let enabled_changed = ui.checkbox(
                    &mut self.auto_learn_enabled,
                    "Enable candidate evaluation after successful isolated QA",
                ).changed();
                if enabled_changed && !self.auto_learn_enabled {
                    self.auto_learn_pending = None;
                    self.auto_learn_status = "Auto-Learn disabled; pending evidence was discarded. An active evaluation will not be adopted.".into();
                }
                ui.label("Regression corpus (must be separate from all training data)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.auto_learn_regression_path)
                            .desired_width(f32::INFINITY)
                            .hint_text("Choose or paste a held-out text file/folder path"),
                    );
                    if ui.button("File…").clicked() {
                        self.choose_auto_learn_regression_file();
                    }
                    if ui.button("Folder…").clicked() {
                        self.choose_auto_learn_regression_folder();
                    }
                });
                ui.small("The evaluator reads at most 1 MiB, requires a complete corpus with at least 32 final-tail examples, and compares loss plus next-character accuracy on the final 15% (up to 512 evenly spaced examples). The app cannot prove that this corpus was never used for training; it rejects overlap with the configured Training Studio source.");
                ui.small("Only completed successful isolated Cargo check/test/Clippy, TypeScript, or authenticated headless-browser QA checks qualify. Browser evidence comes from the actual Chromium run in the no-network disposable namespace and is fingerprinted to that project copy. Failed, timed-out, truncated, unsupported, unauthenticated, or non-isolated results are rejected.");
                if self.auto_learn_pending.is_some() && self.auto_learn_enabled {
                    let elapsed = Instant::now().saturating_duration_since(self.last_user_interaction);
                    if elapsed <= auto_learn::IDLE_DELAY {
                        let remaining = auto_learn::IDLE_DELAY.saturating_sub(elapsed)
                            + Duration::from_millis(1);
                        ui.small(format!(
                            "Waiting for more than 10 seconds without UI input · {:.1}s remaining.",
                            remaining.as_secs_f32()
                        ));
                    } else if self.auto_learn_regression_path.trim().is_empty() {
                        ui.small("QA evidence is ready, but a separate regression corpus is required.");
                    } else if self.regression_corpus_conflicts_with_training_source() {
                        ui.small("The selected regression corpus overlaps the configured training source and cannot be used.");
                    }
                }
                ui.label(&self.auto_learn_status);
                if let Some(quality) = &self.auto_learn_quality {
                    ui.small(format!(
                        "Last guard: {} examples · loss {:.4} → {:.4} · next-character accuracy {:.2}% → {:.2}% · seed {:016x} → {:016x}.",
                        quality.examples,
                        quality.baseline_loss,
                        quality.candidate_loss,
                        quality.baseline_accuracy_percent,
                        quality.candidate_accuracy_percent,
                        quality.baseline_seed,
                        quality.candidate_seed
                    ));
                }
                let can_rollback = self.auto_learn_rollback.as_ref().is_some_and(|(_, accepted)| {
                    self.trained_model.as_ref() == Some(accepted)
                });
                if ui
                    .add_enabled(can_rollback, egui::Button::new("Roll back last Auto-Learn update"))
                    .clicked()
                {
                    self.rollback_last_auto_learn();
                }
                ui.small("Adoption changes only the in-memory seed/model. One previous model is retained for a session-only rollback. Nothing is written to the project or checkpoint files; use the existing Lock Skill action in Training Studio if you want a durable versioned snapshot.");
                if self.auto_learn_pending.is_some()
                    && ui.button("Discard queued QA evidence").clicked()
                {
                    self.auto_learn_pending = None;
                    self.auto_learn_status = "Queued Auto-Learn evidence discarded; no model change was made.".into();
                }
            });
    }
}

fn apply_studio_theme(context: &egui::Context) {
    let mut style = (*context.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = egui::Color32::from_rgb(13, 19, 28);
    style.visuals.window_fill = egui::Color32::from_rgb(22, 30, 42);
    style.visuals.extreme_bg_color = egui::Color32::from_rgb(9, 14, 21);
    style.visuals.faint_bg_color = egui::Color32::from_rgb(27, 36, 49);
    style.visuals.override_text_color = Some(egui::Color32::from_rgb(225, 233, 243));
    style.visuals.hyperlink_color = egui::Color32::from_rgb(102, 190, 255);
    style.visuals.selection.bg_fill = egui::Color32::from_rgb(38, 115, 145);
    style.visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(105, 211, 194));
    style.visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(22, 30, 42);
    style.visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(30, 42, 57);
    style.visuals.widgets.inactive.fg_stroke.color = egui::Color32::from_rgb(209, 220, 234);
    style.visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(42, 62, 80);
    style.visuals.widgets.active.bg_fill = egui::Color32::from_rgb(38, 115, 145);
    style.spacing.item_spacing = egui::vec2(10.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 7.0);
    context.set_style(style);
}

impl eframe::App for SeedCoreApp {
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        if context.input(|input| !input.events.is_empty()) {
            self.last_user_interaction = Instant::now();
        }
        self.poll_events(context);
        self.accept_dropped_corpus_source(context);
        self.accept_dropped_assistant_media(context);

        // Keep product identity and navigation visible while long research panels scroll.
        let mut open_settings = false;
        let mut open_updates = false;
        egui::TopBottomPanel::top("studio_header")
            .frame(egui::Frame::default().fill(egui::Color32::from_rgb(13, 19, 28)))
            .show(context, |ui| {
                ui.add_space(5.0);
                egui::Frame::group(ui.style())
                    .fill(egui::Color32::from_rgb(20, 29, 41))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.heading(egui::RichText::new("Synthexis KeimKern Studio").size(24.0).strong());
                                ui.label(egui::RichText::new("SeedCore Lab  ·  local research workspace").color(egui::Color32::from_rgb(157, 176, 198)));
                            });
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.menu_button("⚙ Settings", |ui| {
                                    ui.label(egui::RichText::new("APP SETTINGS").small().strong());
                                    ui.separator();
                                    let api_running = self
                                        .api_server
                                        .lock()
                                        .map(|server| server.is_some())
                                        .unwrap_or(false);
                                    ui.small(if api_running { "Local API · running" } else { "Local API · stopped" });
                                    if ui.button("Local API & network services…").clicked() {
                                        open_settings = true;
                                        ui.close_menu();
                                    }
                                    if ui.button("Library updates…").clicked() {
                                        open_updates = true;
                                        ui.close_menu();
                                    }
                                    ui.separator();
                                    ui.small("Training and model controls stay with their workspace tools.");
                                }).response.on_hover_text("Settings, network services, and library updates");
                                ui.separator();
                                ui.label(egui::RichText::new("BOUNDED RESEARCH BUILD").small().strong().color(egui::Color32::from_rgb(116, 221, 196)));
                            });
                        });
                        ui.add_space(2.0);
                    });
                ui.add_space(5.0);
            });

        if self.main_tab == MainTab::Assistant {
            egui::TopBottomPanel::bottom("assistant_composer")
                .frame(egui::Frame::default().fill(egui::Color32::from_rgb(13, 19, 28)))
                .show(context, |ui| {
                    ui.add_space(4.0);
                    self.render_chat_composer(ui);
                    ui.add_space(4.0);
                });
        }

        egui::SidePanel::left("studio_navigation")
            .resizable(false)
            .default_width(164.0)
            .show(context, |ui| self.render_studio_navigation(ui));

        if self.main_tab == MainTab::Assistant && self.chat_sidebar_open {
            egui::SidePanel::left("saved_chat_sessions")
                .resizable(true)
                .default_width(250.0)
                .show(context, |ui| self.render_chat_sessions_sidebar(ui));
        }

        egui::CentralPanel::default().show(context, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add_space(8.0);
                    match self.main_tab {
                        MainTab::CoreLab => self.render_core_lab(ui),
                        MainTab::TrainingStudio => self.render_training_studio(ui),
                        MainTab::Architecture => self.render_architecture_lab(ui),
                        MainTab::Assistant => self.render_assistant(ui),
                        MainTab::Community => community_contributions_ui::render_panel(
                            ui,
                            &mut self.community_contributions,
                            &mut self.community_contributions_status,
                        ),
                        MainTab::Updates => self.update_ui.render_panel(
                            ui,
                            context,
                            &mut self.community_contributions,
                            &mut self.community_contributions_status,
                        ),
                    }
                    ui.add_space(12.0);
                });
        });
        if open_settings {
            self.settings_open = true;
        }
        if open_updates {
            self.main_tab = MainTab::Updates;
        }
        self.render_settings_window(context);
        self.render_confirmation(context);
        if self.auto_learn_running
            || self.auto_learn_pending.as_ref().is_some_and(|_| {
                !auto_learn::idle_delay_elapsed(self.last_user_interaction, Instant::now())
            })
        {
            context.request_repaint_after(Duration::from_millis(250));
        }
        self.spawn_idle_auto_learn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auto_learn_test_model(seed: u64) -> training::SeededContextModel {
        training::SeededContextModel {
            seed,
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
        }
    }

    fn auto_learn_test_report(success: bool) -> sandbox::CheckReport {
        sandbox::CheckReport {
            kind: sandbox::CheckKind::CargoTest,
            phase: sandbox::CheckPhase::CompilerCheck,
            success,
            exit_code: Some(if success { 0 } else { 1 }),
            process_status: if success {
                "exit status: 0"
            } else {
                "exit status: 1"
            }
            .into(),
            timed_out: false,
            stdout: String::new(),
            stderr: String::new(),
            output_truncated: false,
            copied_files: 1,
            copied_bytes: 16,
            omitted_symlinks: 0,
            patch_applied_to_copy: false,
            elapsed_ms: 1,
            command_summary: "cargo test --offline (isolated copy)".into(),
            project_fingerprint: Some(0x1234),
        }
    }

    fn auto_learn_test_quality(
        baseline: &training::SeededContextModel,
        candidate: &training::SeededContextModel,
        accepted: bool,
    ) -> training::AutoLearnQualityReport {
        training::AutoLearnQualityReport {
            baseline_seed: baseline.seed,
            candidate_seed: candidate.seed,
            examples: 32,
            baseline_loss: 1.0,
            candidate_loss: 1.0,
            baseline_accuracy_percent: 50.0,
            candidate_accuracy_percent: 50.0,
            accepted,
            reason: "test result".into(),
        }
    }

    #[test]
    fn assistant_has_separate_q_and_a_and_coding_modes() {
        assert_ne!(AssistantMode::GeneralQuestion, AssistantMode::CodingDiff);
        let app = SeedCoreApp::default();
        assert_eq!(app.main_tab, MainTab::Assistant);
        assert!(!app.settings_open, "the Settings window starts closed");
        assert!(app.last_user_message.is_empty());
    }

    #[test]
    fn project_notes_cannot_be_saved_into_a_different_workspace() {
        let base = std::env::temp_dir().join(format!(
            "keimkern-ui-notes-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let original_root = base.join("original");
        let other_root = base.join("other");
        std::fs::create_dir_all(&original_root).unwrap();
        std::fs::create_dir_all(&other_root).unwrap();
        let mut app = SeedCoreApp {
            project_notes: "Do not copy these notes.".into(),
            project_notes_root: Some(original_root.clone()),
            project_notes_dirty: true,
            ..Default::default()
        };

        app.save_project_notes(&other_root);

        assert!(app.project_notes_dirty);
        assert!(!other_root.join(workspace::PROJECT_NOTES_PATH).exists());
        assert!(app
            .project_notes_status
            .contains("cannot be written to a different project"));
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn auto_learn_queues_only_positive_isolated_evidence_without_mutating_model() {
        let baseline = auto_learn_test_model(1);
        let mut app = SeedCoreApp {
            trained_model: Some(baseline.clone()),
            ..Default::default()
        };

        app.queue_auto_learn_evidence(&auto_learn_test_report(true));
        assert!(app.auto_learn_pending.is_some());
        assert_eq!(app.trained_model, Some(baseline.clone()));

        app.queue_auto_learn_evidence(&auto_learn_test_report(false));
        assert!(app.auto_learn_pending.is_none());
        assert_eq!(app.trained_model, Some(baseline));
        assert!(app.auto_learn_status.contains("Rejected"));
    }

    #[test]
    fn stale_auto_learn_result_is_discarded_after_user_activity() {
        let baseline = auto_learn_test_model(1);
        let candidate = auto_learn_test_model(2);
        let mut app = SeedCoreApp {
            trained_model: Some(baseline.clone()),
            ..Default::default()
        };
        let result = auto_learn::AutoLearnRun {
            candidate_model: candidate.clone(),
            quality: auto_learn_test_quality(&baseline, &candidate, true),
        };
        app.event_sender
            .send(AppEvent::AutoLearnCompleted {
                interaction_token: app.last_user_interaction - Duration::from_millis(1),
                baseline_model: baseline.clone(),
                result: Ok(result),
            })
            .unwrap();

        app.poll_events(&egui::Context::default());

        assert_eq!(app.trained_model, Some(baseline));
        assert!(app.auto_learn_rollback.is_none());
        assert!(app.auto_learn_status.contains("Candidate discarded"));
    }

    #[test]
    fn accepted_auto_learn_result_can_be_rolled_back_in_session() {
        let baseline = auto_learn_test_model(1);
        let candidate = auto_learn_test_model(2);
        let mut app = SeedCoreApp {
            trained_model: Some(baseline.clone()),
            ..Default::default()
        };
        let result = auto_learn::AutoLearnRun {
            candidate_model: candidate.clone(),
            quality: auto_learn_test_quality(&baseline, &candidate, true),
        };
        app.event_sender
            .send(AppEvent::AutoLearnCompleted {
                interaction_token: app.last_user_interaction,
                baseline_model: baseline.clone(),
                result: Ok(result),
            })
            .unwrap();

        app.poll_events(&egui::Context::default());
        assert_eq!(app.trained_model, Some(candidate));
        assert!(app.auto_learn_rollback.is_some());

        app.rollback_last_auto_learn();
        assert_eq!(app.trained_model, Some(baseline));
        assert!(app.auto_learn_rollback.is_none());
    }

    #[test]
    fn new_gui_session_selects_ttt_chimera_for_staged_training() {
        let app = SeedCoreApp::default();
        let runnable = app
            .architecture_draft
            .runnable_architecture()
            .expect("the initial GUI architecture must be runnable");
        assert_eq!(
            runnable.mixer_kinds,
            vec![
                architecture::RunnableMixerKind::StateMatrix,
                architecture::RunnableMixerKind::LivConvolution,
                architecture::RunnableMixerKind::TttE2eHiddenState,
                architecture::RunnableMixerKind::Rosa,
                architecture::RunnableMixerKind::GatedDeltaNet,
                architecture::RunnableMixerKind::JepaPredictor,
            ]
        );
        assert_eq!(
            runnable.adapter_order,
            vec![architecture::PostStackAdapterKind::SuLora]
        );
        assert!(!runnable.rosa_adapter);
        assert!(runnable.sulora_adapter.is_some());
        assert!(app
            .architecture_draft
            .included_layers()
            .any(|layer| layer.kind == architecture::LayerKind::TttE2e));

        let staged_training = training::RecurrentCompositionConfig::from(&runnable);
        assert_eq!(staged_training.mixer_kinds, runnable.mixer_kinds);
        assert_eq!(staged_training.adapter_order, runnable.adapter_order);
        assert_eq!(staged_training.sulora_adapter, runnable.sulora_adapter);

        let legacy = architecture::ArchitectureDraft::default()
            .runnable_architecture()
            .expect("the source-compatible architecture default remains runnable");
        assert_eq!(
            legacy.mixer_kinds,
            vec![architecture::RunnableMixerKind::TanhRnn]
        );
        assert!(legacy.adapter_order.is_empty());
    }

    #[test]
    fn pseudo_answer_never_short_circuits_an_attachment() {
        assert!(pseudo_short_circuit_allowed(false));
        assert!(!pseudo_short_circuit_allowed(true));
    }

    #[test]
    fn training_spawn_refuses_second_concurrent_job() {
        let mut app = SeedCoreApp::default();
        app.corpus_path = "/tmp/corpus.txt".to_string();
        app.corpus_training_running = true;
        let cancel_before = app.corpus_training_cancel.is_some();
        app.spawn_corpus_training();
        app.spawn_token_corpus_training();
        app.spawn_two_phase_training();
        app.spawn_seed_optimizer_comparison();
        assert_eq!(app.corpus_training_status, TRAINING_ALREADY_RUNNING);
        assert_eq!(app.token_training_status, TRAINING_ALREADY_RUNNING);
        assert_eq!(app.seed_optimizer_status, TRAINING_ALREADY_RUNNING);
        // The running job's cancel flag was not overwritten.
        assert_eq!(app.corpus_training_cancel.is_some(), cancel_before);
        assert!(app.corpus_training_running);
    }

    #[test]
    fn core_lab_training_slot_is_single_claim() {
        // Serialize against other tests touching the static slot by
        // claiming first; if another test holds it, skip assertions
        // that require ownership.
        if !try_claim_core_lab_training() {
            return;
        }
        assert!(!try_claim_core_lab_training());
        drop(TrainingJobGuard);
        assert!(try_claim_core_lab_training());
        drop(TrainingJobGuard);
    }

    #[test]
    fn transcript_fingerprint_detects_append_and_clear() {
        let a = transcript_fingerprint("hello");
        assert_eq!(a, transcript_fingerprint("hello"));
        assert_ne!(a, transcript_fingerprint("hello world"));
        assert_ne!(a, transcript_fingerprint(""));
        let long = "x".repeat(10_000);
        assert_ne!(
            transcript_fingerprint(&long),
            transcript_fingerprint(&format!("{long}y"))
        );
    }

    #[test]
    fn composer_attachment_helpers_classify_label_and_clear_slots() {
        assert_eq!(
            ConditioningMedia::from_path(std::path::Path::new("/tmp/Photo.JPG")),
            Some(ConditioningMedia::Image)
        );
        assert_eq!(
            ConditioningMedia::from_path(std::path::Path::new("clip.webm")),
            Some(ConditioningMedia::Video)
        );
        assert_eq!(
            ConditioningMedia::from_path(std::path::Path::new("notes.txt")),
            None
        );
        assert_eq!(
            ConditioningMedia::Image.chip_label("/home/user/pictures/cat.png"),
            "Image · cat.png"
        );
        let long = ConditioningMedia::Audio
            .chip_label("/tmp/a-very-long-recording-file-name-here.wav");
        assert!(long.starts_with("Audio · a-very-long"), "{long}");
        assert!(long.ends_with('…'), "{long}");

        let mut app = SeedCoreApp::default();
        assert!(app.composer_attachments().is_empty());
        app.set_composer_attachment(
            ConditioningMedia::Video,
            "  /tmp/clip.mp4  ".to_string(),
        );
        app.set_composer_attachment(
            ConditioningMedia::Image,
            "/tmp/cat.png".to_string(),
        );
        // Slot order is image → audio → video regardless of attach order,
        // and pasted paths are trimmed for inference.
        assert_eq!(
            app.composer_attachments(),
            vec![
                (ConditioningMedia::Image, "/tmp/cat.png".to_string()),
                (ConditioningMedia::Video, "/tmp/clip.mp4".to_string()),
            ]
        );
        app.remove_composer_attachment(ConditioningMedia::Image);
        assert_eq!(
            app.composer_attachments(),
            vec![(ConditioningMedia::Video, "/tmp/clip.mp4".to_string())]
        );
        assert_eq!(app.assistant_image_status, "No image attached.");
        app.clear_composer_attachments();
        assert!(app.composer_attachments().is_empty());
    }

    #[test]
    fn successful_send_clears_composer_attachments_but_failed_send_keeps_them() {
        let mut app = SeedCoreApp {
            assistant_mode: AssistantMode::GeneralQuestion,
            task: "Describe this".to_string(),
            ..Default::default()
        };
        app.set_composer_attachment(
            ConditioningMedia::Image,
            "/tmp/cat.png".to_string(),
        );
        // Validation failure (corpus index enabled, no parent chosen)
        // returns before sending, so the attachment stays in the chatbar.
        app.include_local_corpus_index = true;
        app.spawn_generation();
        assert!(!app.generation_running);
        assert_eq!(app.composer_attachments().len(), 1);

        app.include_local_corpus_index = false;
        app.spawn_generation();
        assert!(app.generation_running);
        assert!(app.task.is_empty());
        assert!(
            app.composer_attachments().is_empty(),
            "attachments clear with the sent message"
        );
    }

    #[test]
    fn assistant_requires_its_procedural_checkpoint_and_has_no_model_fallback() {
        let mut app = SeedCoreApp {
            assistant_mode: AssistantMode::GeneralQuestion,
            task: "Explain a simple loop".to_string(),
            ..Default::default()
        };
        app.spawn_generation();

        // Pseudo-AI-first design: generation thread runs pseudo tiers
        // before any checkpoint escalation; no model fallback is loaded.
        assert!(app.generation_running);
        assert!(app.assistant_status.contains("Pseudo-AI"));
    }

    #[test]
    fn session_pin_restores_model_and_remains_available_for_repeated_rollback() {
        let pinned = training::SeededContextModel {
            seed: 1,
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
        let changed = training::SeededContextModel {
            seed: 2,
            coefficients: vec![0.7, 0.8],
            ..pinned.clone()
        };
        let mut app = SeedCoreApp {
            trained_model: Some(pinned.clone()),
            prediction_output: "stale prediction".to_string(),
            ..Default::default()
        };

        app.pin_current_model();
        app.trained_model = Some(changed.clone());
        app.rollback_to_pinned_model();

        assert_eq!(app.trained_model, Some(pinned.clone()));
        assert_eq!(app.pinned_model, Some(pinned.clone()));
        assert!(app.prediction_output.is_empty());
        assert!(app.model_pin_status.contains("Rolled back"));

        app.trained_model = Some(changed);
        app.rollback_to_pinned_model();
        assert_eq!(app.trained_model, Some(pinned.clone()));
        assert_eq!(app.pinned_model, Some(pinned));
    }

    #[test]
    fn persistent_snapshot_restores_model_without_changing_session_pin_or_files() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let folder = std::env::temp_dir().join(format!(
            "seedcore-app-persistent-pin-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let base_path = folder.join("rollback.json");
        let pinned_model = training::SeededContextModel {
            seed: 1,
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
        let changed_model = training::SeededContextModel {
            seed: 2,
            coefficients: vec![0.7, 0.8],
            ..pinned_model.clone()
        };
        let session_pin = training::SeededContextModel {
            seed: 3,
            ..pinned_model.clone()
        };
        let mut app = SeedCoreApp {
            trained_model: Some(pinned_model.clone()),
            pinned_model: Some(session_pin.clone()),
            persistent_pin_path: base_path.to_string_lossy().into_owned(),
            prediction_output: "stale prediction".to_string(),
            ..Default::default()
        };

        app.save_persistent_model_snapshot();
        assert_eq!(app.trained_model, Some(pinned_model.clone()));
        assert!(app.persistent_pin_status.contains("Saved persistent"));
        app.trained_model = Some(changed_model);
        app.restore_latest_persistent_model_snapshot();

        assert_eq!(app.trained_model, Some(pinned_model));
        assert_eq!(app.pinned_model, Some(session_pin));
        assert!(app.prediction_output.is_empty());
        assert!(app
            .persistent_pin_status
            .contains("Restored latest snapshot"));
        assert!(base_path.is_file());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn optimizer_result_requires_explicit_adoption_before_replacing_active_model() {
        let active = training::SeededContextModel {
            seed: 1,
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
        let selected = training::SeededContextModel {
            seed: 2,
            ..active.clone()
        };
        let baseline = training::SeedCandidateEvaluation {
            seed: active.seed,
            validation_loss: 1.2,
            validation_accuracy_percent: 40.0,
            epochs_completed: 1,
        };
        let chosen = training::SeedCandidateEvaluation {
            seed: selected.seed,
            validation_loss: 1.0,
            validation_accuracy_percent: 50.0,
            epochs_completed: 1,
        };
        let report = training::SeedOptimizerComparisonReport {
            baseline: baseline.clone(),
            baseline_model: active.clone(),
            spsa: training::SeedOptimizerMethodReport {
                best: chosen.clone(),
                best_model: selected.clone(),
                candidates: vec![chosen.clone()],
                steps_completed: 1,
            },
            evolutionary: training::SeedOptimizerMethodReport {
                best: baseline.clone(),
                best_model: active.clone(),
                candidates: vec![baseline.clone()],
                steps_completed: 1,
            },
            candidates_per_optimizer: 2,
            epochs_per_candidate: 1,
            total_candidate_fits: 3,
            cancelled: false,
            independent_test: training::SeedOptimizerIndependentTestReport {
                examples: 15,
                baseline: training::SeedOptimizerTestCandidate {
                    seed: active.seed,
                    loss: 1.3,
                    accuracy_percent: 38.0,
                },
                spsa_best: training::SeedOptimizerTestCandidate {
                    seed: selected.seed,
                    loss: 1.1,
                    accuracy_percent: 48.0,
                },
                evolutionary_best: training::SeedOptimizerTestCandidate {
                    seed: active.seed,
                    loss: 1.3,
                    accuracy_percent: 38.0,
                },
            },
        };
        let mut app = SeedCoreApp {
            trained_model: Some(active.clone()),
            ..Default::default()
        };
        let _ = app
            .event_sender
            .send(AppEvent::SeedOptimizerComparison(Box::new(Ok(report))));
        app.poll_events(&egui::Context::default());

        assert_eq!(app.trained_model, Some(active));
        assert!(app.seed_optimizer_comparison.is_some());
        app.adopt_seed_optimizer_model(SeedOptimizerChoice::Spsa);
        assert_eq!(app.trained_model, Some(selected));
        assert!(app.seed_optimizer_comparison.is_some());
    }

    #[test]
    fn pin_and_rollback_are_blocked_while_training_is_running() {
        let model = training::SeededContextModel {
            seed: 1,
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
        let mut app = SeedCoreApp {
            trained_model: Some(model.clone()),
            corpus_training_running: true,
            ..Default::default()
        };

        app.pin_current_model();
        assert!(app.pinned_model.is_none());
        app.pinned_model = Some(model.clone());
        app.trained_model = None;
        app.rollback_to_pinned_model();

        assert!(app.trained_model.is_none());
        assert_eq!(app.pinned_model, Some(model));
        assert!(app.model_pin_status.contains("Wait for training"));
    }

    #[test]
    fn cancellation_request_sets_the_worker_flag_once() {
        let cancellation = Arc::new(AtomicBool::new(false));
        let mut app = SeedCoreApp {
            corpus_training_running: true,
            corpus_training_cancel: Some(Arc::clone(&cancellation)),
            ..Default::default()
        };

        app.request_corpus_training_cancel();

        assert!(cancellation.load(Ordering::Relaxed));
        assert!(app
            .corpus_training_status
            .contains("active training epoch will finish"));
    }

    #[test]
    fn folder_preview_uses_shared_corpus_loader_and_reports_source_counts() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let folder = std::env::temp_dir().join(format!(
            "seedcore-corpus-preview-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(folder.join("src")).unwrap();
        std::fs::write(folder.join("README.md"), "A small project overview.\n").unwrap();
        std::fs::write(folder.join("src/lib.rs"), "pub fn example() {}\n").unwrap();
        let expected_source = training::read_corpus_source(&folder).unwrap();
        let mut app = SeedCoreApp {
            corpus_path: folder.to_string_lossy().into_owned(),
            ..Default::default()
        };

        app.preview_corpus_source();

        assert_eq!(
            app.corpus_preview,
            String::from_utf8_lossy(&expected_source.bytes)
                .chars()
                .take(3_000)
                .collect::<String>()
        );
        assert!(app.corpus_preview.contains("project overview"));
        assert!(app.corpus_preview.contains("pub fn example"));
        assert!(app.corpus_status.contains("2 file(s)"));
        assert!(app.corpus_status.contains("2 directories scanned"));
        assert!(app
            .corpus_status
            .contains("training rereads the same bounded source"));

        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn paired_dataset_ui_actions_add_reorder_remove_and_validate_examples() {
        let mut app = SeedCoreApp::default();
        let entry = |name: &str, target: &str| training::PairedMediaManifestEntry {
            media_paths: vec![PathBuf::from(name)],
            prompt: format!("prompt for {name}"),
            target: target.to_string(),
        };

        app.append_paired_media_entry(entry("first.png", "one"))
            .unwrap();
        app.append_paired_media_entry(entry("second.wav", "two"))
            .unwrap();
        app.append_paired_media_entry(entry("third.mp4", "three"))
            .unwrap();
        assert_eq!(app.paired_media_dataset.len(), 3);
        app.append_paired_media_part(0, PathBuf::from("first.wav"))
            .unwrap();
        app.append_paired_media_part(0, PathBuf::from("first.mp4"))
            .unwrap();
        assert!(app.move_paired_media_part(0, 2, -1));
        assert!(app.move_paired_media_part(0, 1, -1));
        assert_eq!(
            app.paired_media_dataset[0].media_paths,
            vec![
                PathBuf::from("first.mp4"),
                PathBuf::from("first.png"),
                PathBuf::from("first.wav")
            ]
        );
        assert!(app.remove_paired_media_part(0, 1));
        assert!(app.remove_paired_media_part(0, 0));
        assert!(!app.remove_paired_media_part(0, 0));
        assert!(!app.move_paired_media_part(0, 0, -1));
        assert!(app.move_paired_media_entry(2, -2));
        assert_eq!(
            app.paired_media_dataset[0].media_paths[0],
            PathBuf::from("third.mp4")
        );
        assert!(app.move_paired_media_entry(0, 1));
        assert_eq!(
            app.paired_media_dataset[1].media_paths[0],
            PathBuf::from("third.mp4")
        );
        assert!(app.remove_paired_media_entry(1));
        assert_eq!(app.paired_media_dataset.len(), 2);
        assert!(!app.remove_paired_media_entry(99));
        assert!(!app.move_paired_media_entry(0, -1));

        let invalid = app.append_paired_media_entry(entry("empty.png", "  "));
        assert!(invalid.unwrap_err().contains("target must contain"));
        assert_eq!(app.paired_media_dataset.len(), 2);
        let too_many_parts = training::PairedMediaManifestEntry {
            media_paths: vec![PathBuf::from("part.png"); training::MAX_MEDIA_PARTS_PER_EXAMPLE + 1],
            prompt: String::new(),
            target: "valid target".into(),
        };
        assert!(app
            .append_paired_media_entry(too_many_parts)
            .unwrap_err()
            .contains("1–8 ordered media parts"));
        assert_eq!(app.paired_media_dataset.len(), 2);
    }
}
