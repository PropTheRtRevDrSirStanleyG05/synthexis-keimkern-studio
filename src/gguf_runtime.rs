//! Local GGUF discovery and inference via llama.cpp CPU with optional GPU offload.
//!
//! llama.cpp executes the GGUF's native graph. When supplied with a tokenized
//! Keim model, this module also runs the project's Chimera recurrence and
//! fuses its next-token scores into llama.cpp candidates before sampling.
//! This is an additive logit bridge, not a replacement for native attention or
//! recurrence; calls without an attached Keim model remain inference-only.

use crate::keimkern::{KeimModel, KeimState};
#[cfg(feature = "gguf-llama-cpu")]
use crate::universal_tokenizer::{
    encode_common_text_for_chimera, ModelEmbeddingAlignment, ModelSpecialKind, ModelSpecialToken,
    ModelTokenIdentity, SourceEmbeddingPair, UniversalInputToken,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InferenceOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub elapsed_ms: u128,
    pub chimera_steps: usize,
    pub chimera_fused_steps: usize,
    pub chimera_generated_tokens: usize,
    pub chimera_eog_tokens_stepped: usize,
    pub chimera_jepa_prompt_steps: usize,
    pub chimera_jepa_generated_steps: usize,
    pub chimera_jepa_eog_steps: usize,
    pub chimera_ttt_prompt_steps: usize,
    pub chimera_ttt_generated_steps: usize,
    pub chimera_ttt_eog_steps: usize,
    pub chimera_vocab_matches: usize,
    pub chimera_mapped_pieces: usize,
    pub chimera_unused_tokens: usize,
    pub chimera_vocab_size: usize,
    pub chimera_typed_token_projection_verified: bool,
    pub chimera_semantic_alignment_verified: bool,
    pub chimera_typed_special_tokens: usize,
    pub chimera_projected_text_tokens: usize,
    pub chimera_tuning_input_cosine: f64,
    pub chimera_tuning_output_cosine: f64,
    pub chimera_alignment_tuning_samples: usize,
    pub chimera_alignment_fit_method: &'static str,
    pub chimera_alignment_evaluation_mode: &'static str,
    pub chimera_semantic_alignment_status: &'static str,
    pub settings: InferenceSettings,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceSettings {
    pub requested_context_tokens: usize,
    pub context_tokens: usize,
    pub rolling_window: bool,
    pub context_overlap_tokens: usize,
    pub context_window_rolls: usize,
    pub context_tokens_dropped: usize,
    pub prompt_tokens_truncated: usize,
    pub batch_tokens: usize,
    pub microbatch_tokens: usize,
    pub decode_threads: usize,
    pub batch_threads: usize,
    pub device: String,
    pub kv_cache_k: String,
    pub kv_cache_v: String,
    pub kv_cache_status: String,
    pub sampling_source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufFileInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub size_bytes: u64,
    pub source: String,
    pub quantization: Option<String>,
    pub architecture: Option<String>,
    pub family: String,
    pub runtime_status: String,
    pub artifact_verification: String,
    pub chimera_status: String,
    pub sampler_metadata: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
struct SamplerSettings {
    temperature: f32,
    top_p: f32,
    top_k: Option<i32>,
    min_p: Option<f32>,
    typical_p: Option<f32>,
    repeat_penalty: f32,
    repeat_last_n: i32,
    frequency_penalty: f32,
    presence_penalty: f32,
    source: String,
}

impl Default for SamplerSettings {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: None,
            min_p: None,
            typical_p: None,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            source: "conservative defaults".to_string(),
        }
    }
}

fn sampler_setting_name(key: &str) -> Option<&'static str> {
    match key.rsplit('.').next()?.to_ascii_lowercase().as_str() {
        "temperature" | "temp" => Some("temperature"),
        "top_p" => Some("top_p"),
        "top_k" => Some("top_k"),
        "min_p" => Some("min_p"),
        "typical_p" => Some("typical_p"),
        "repeat_penalty" | "repetition_penalty" => Some("repeat_penalty"),
        "repeat_last_n" => Some("repeat_last_n"),
        "frequency_penalty" => Some("frequency_penalty"),
        "presence_penalty" => Some("presence_penalty"),
        _ => None,
    }
}

fn valid_sampler_number(name: &str, value: f32) -> bool {
    if !value.is_finite() {
        return false;
    }
    let in_range = match name {
        "temperature" => (0.0..=2.0).contains(&value),
        "top_p" | "typical_p" => (0.01..=1.0).contains(&value),
        "top_k" | "repeat_last_n" => (0.0..=4096.0).contains(&value) && value.fract() == 0.0,
        "min_p" => (0.0..=1.0).contains(&value),
        "repeat_penalty" => (0.5..=2.0).contains(&value),
        "frequency_penalty" | "presence_penalty" => (-2.0..=2.0).contains(&value),
        _ => false,
    };
    in_range
}

fn metadata_sampler_value(metadata: &[(String, String)], name: &str) -> Option<f32> {
    metadata.iter().find_map(|(key, value)| {
        (sampler_setting_name(key) == Some(name))
            .then(|| value.trim().parse::<f32>().ok())
            .flatten()
            .filter(|value| valid_sampler_number(name, *value))
    })
}

fn config_sampler_value(config: &serde_json::Value, name: &str) -> Option<f32> {
    config.as_object()?.iter().find_map(|(key, value)| {
        if sampler_setting_name(key) != Some(name) {
            return None;
        }
        let value = value
            .as_f64()
            .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))?;
        let value = value as f32;
        valid_sampler_number(name, value).then_some(value)
    })
}

fn resolve_sampler_settings(
    metadata: &[(String, String)],
    generation_config: Option<&serde_json::Value>,
) -> SamplerSettings {
    let mut settings = SamplerSettings::default();
    let mut used_metadata = false;
    let mut used_config = false;
    let mut used_defaults = false;

    macro_rules! choose_value {
        ($name:literal, $field:ident) => {{
            if let Some(value) = metadata_sampler_value(metadata, $name) {
                settings.$field = value;
                used_metadata = true;
            } else if let Some(config) = generation_config {
                if let Some(value) = config_sampler_value(config, $name) {
                    settings.$field = value;
                    used_config = true;
                } else {
                    used_defaults = true;
                }
            } else {
                used_defaults = true;
            }
        }};
    }

    choose_value!("temperature", temperature);
    if generation_config
        .and_then(|config| config.get("do_sample"))
        .and_then(serde_json::Value::as_bool)
        == Some(false)
        && metadata_sampler_value(metadata, "temperature").is_none()
    {
        settings.temperature = 0.0;
        used_config = true;
    }
    choose_value!("top_p", top_p);
    choose_value!("repeat_penalty", repeat_penalty);
    choose_value!("frequency_penalty", frequency_penalty);
    choose_value!("presence_penalty", presence_penalty);

    if let Some(value) = metadata_sampler_value(metadata, "repeat_last_n") {
        settings.repeat_last_n = value as i32;
        used_metadata = true;
    } else if let Some(value) =
        generation_config.and_then(|config| config_sampler_value(config, "repeat_last_n"))
    {
        settings.repeat_last_n = value as i32;
        used_config = true;
    } else {
        used_defaults = true;
    }

    settings.top_k = metadata_sampler_value(metadata, "top_k")
        .or_else(|| generation_config.and_then(|config| config_sampler_value(config, "top_k")))
        .map(|value| value as i32);
    settings.min_p = metadata_sampler_value(metadata, "min_p")
        .or_else(|| generation_config.and_then(|config| config_sampler_value(config, "min_p")));
    settings.typical_p = metadata_sampler_value(metadata, "typical_p")
        .or_else(|| generation_config.and_then(|config| config_sampler_value(config, "typical_p")));
    for name in ["top_k", "min_p", "typical_p"] {
        if metadata_sampler_value(metadata, name).is_some() {
            used_metadata = true;
        } else if generation_config
            .and_then(|config| config_sampler_value(config, name))
            .is_some()
        {
            used_config = true;
        } else {
            used_defaults = true;
        }
    }

    let mut sources = Vec::new();
    if used_metadata {
        sources.push("GGUF metadata");
    }
    if used_config {
        sources.push("generation_config.json");
    }
    if used_defaults {
        sources.push("conservative defaults");
    }
    settings.source = sources.join(" + ");
    settings
}

fn nearby_generation_config(path: &Path) -> Option<serde_json::Value> {
    const MAX_CONFIG_BYTES: u64 = 1_048_576;
    let config_path = path.parent()?.join("generation_config.json");
    let metadata = std::fs::metadata(&config_path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_CONFIG_BYTES {
        return None;
    }
    let bytes = std::fs::read(config_path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GgufDevice {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CuratedModel {
    pub name: &'static str,
    pub family: &'static str,
    pub parameters: &'static str,
    pub repository_url: &'static str,
    pub recommended_quant: &'static str,
    pub support_note: &'static str,
    pub chimera_status: &'static str,
}

pub const INFERENCE_ONLY_CHIMERA_STATUS: &str =
    "Inference-only: no Chimera bridge was attached; native GGUF attention/recurrence remain active.";
pub const CHIMERA_BRIDGE_AVAILABLE_STATUS: &str =
    "Exact-artifact structural status is unverified until combined generation. Offline bridge-only held-out token-identity projection does not establish useful semantic-generation behavior; semantic alignment remains blocked.";
pub const CHIMERA_LOGIT_BRIDGE_STATUS: &str =
    "For this exact artifact, combined generation structurally routes prompt/generated tokens through typed text/control/EOG inputs and fuses Chimera scores before sampling; the native GGUF graph remains active. Semantic alignment is not verified.";
pub const CHIMERA_SEMANTIC_ALIGNMENT_BLOCKED_STATUS: &str =
    "BLOCKED: an offline bridge-only held-out token-identity projection exists, but it does not test prompts or generation; useful semantic influence remains unverified.";
const CHIMERA_ALIGNMENT_FIT_METHOD: &str = "centered-ridge-alpha-1.0";
const CHIMERA_ALIGNMENT_EVALUATION_MODE: &str =
    "offline-bridge-only-heldout-token-identity-projection";
const MAX_ALIGNMENT_ANCHORS: usize = 1_024;
const MIN_INITIAL_ALIGNMENT_ANCHORS: usize = 64;

fn should_select_alignment_anchor(selected_count: usize, llama_id: usize, stride: usize) -> bool {
    selected_count < MAX_ALIGNMENT_ANCHORS
        && (selected_count < MIN_INITIAL_ALIGNMENT_ANCHORS || llama_id % stride == 0)
}

pub const ARTIFACT_METADATA_ONLY_STATUS: &str =
    "GGUF metadata parsed; this exact file has not yet been loaded or generation-tested by llama.cpp.";
const CHIMERA_LOGIT_STRENGTH: f32 = 0.35;

fn auto_context_size(requested: usize, model_size_bytes: u64, using_gpu: bool) -> usize {
    const GIB: u64 = 1_073_741_824;
    let requested = requested.clamp(256, 32_768);
    let safe_cap = if using_gpu {
        if model_size_bytes >= 8 * GIB {
            1_024
        } else if model_size_bytes >= 4 * GIB {
            2_048
        } else {
            4_096
        }
    } else if model_size_bytes >= 4 * GIB {
        1_024
    } else if model_size_bytes >= 2 * GIB {
        2_048
    } else {
        4_096
    };
    requested.min(safe_cap).max(256)
}

fn rolling_overlap_tokens(context_size: usize) -> usize {
    (context_size / 4)
        .clamp(32, 128)
        .min(context_size.saturating_sub(1))
}

fn effective_context_size(requested: usize, runtime_cap: usize) -> usize {
    requested
        .clamp(256, 32_768)
        .min(runtime_cap.clamp(256, 32_768))
        .max(256)
}

fn gguf_finish_reason(stopped_by_eog: bool) -> &'static str {
    if stopped_by_eog {
        "stop"
    } else {
        "length"
    }
}

fn auto_thread_counts(using_gpu: bool) -> (usize, usize) {
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    let decode = if using_gpu {
        available.min(4)
    } else {
        available.saturating_sub(1).max(1).min(8)
    };
    (decode.max(1), available.min(8).max(1))
}

/// Curated, small Gemma 4 and Qwen 3.5 GGUF sources. Model files are never
/// copied into an application-managed library; users select files in place.
pub const CURATED_MODELS: &[CuratedModel] = &[
    CuratedModel {
        name: "Gemma 4 E2B-it",
        family: "Gemma 4",
        parameters: "E2B",
        repository_url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF",
        recommended_quant: "Q4_K_M (~3.11 GB); Unsloth UD quants are also listed in the repository",
        support_note: "llama.cpp CPU by default; optional CUDA uses all-layer offload and the RTX 3070 preset targets SM 8.6. Exact quant load remains artifact-checked.",
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS,
    },
    CuratedModel {
        name: "Gemma 4 E4B-it",
        family: "Gemma 4",
        parameters: "E4B",
        repository_url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF",
        recommended_quant: "Q4_K_M (~4.98 GB); Q3_K_M is smaller",
        support_note: "llama.cpp CPU by default; optional CUDA uses all-layer offload and the RTX 3070 preset targets SM 8.6. Exact quant load remains artifact-checked.",
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS,
    },
    CuratedModel {
        name: "Qwen3.5-9B",
        family: "Qwen 3.5",
        parameters: "9B",
        repository_url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF",
        recommended_quant: "Unsloth UD-Q3_K_XL (~5.05 GB; UD IQ2/IQ3 also listed); Q4_K_M (~5.68 GB)",
        support_note: "llama.cpp GGUF path; this 9B artifact was not inference-tested here.",
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS,
    },
    CuratedModel {
        name: "Qwen3.5-4B",
        family: "Qwen 3.5",
        parameters: "4B",
        repository_url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF",
        recommended_quant: "Unsloth UD-Q4_K_XL (~2.91 GB) or Q4_K_M (~2.74 GB)",
        support_note: "llama.cpp GGUF path; exact 4B quant needs an artifact load/inference check.",
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS,
    },
    CuratedModel {
        name: "Qwen3.5-2B",
        family: "Qwen 3.5",
        parameters: "2B",
        repository_url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF",
        recommended_quant: "Q4_K_M (~1.28 GB) or a smaller quantization",
        support_note: "llama.cpp GGUF path; exact 2B quant needs an artifact load/inference check.",
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS,
    },
    CuratedModel {
        name: "Qwen3.5-0.8B",
        family: "Qwen 3.5",
        parameters: "0.8B",
        repository_url: "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF",
        recommended_quant: "Q4_K_M (~533 MB) or a smaller quantization",
        support_note: "llama.cpp GGUF path; exact 0.8B quant needs an artifact load/inference check.",
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS,
    },
];

pub struct GgufRuntime {
    engine: Mutex<InferenceEngine>,
    model_path: PathBuf,
    architecture: String,
    model_name: String,
    source: String,
    quantization: Option<String>,
    backend_name: String,
    device_status: String,
    max_context_size: usize,
}

enum InferenceEngine {
    #[cfg(feature = "gguf-llama-cpu")]
    Llama(LlamaRuntime),
    #[cfg(not(feature = "gguf-llama-cpu"))]
    Unavailable,
}

#[cfg(feature = "gguf-llama-cpu")]
struct LlamaRuntime {
    model: llama_cpp_2::model::LlamaModel,
    model_path: PathBuf,
    artifact_fingerprint: u64,
    context_size: usize,
    requested_context_size: usize,
    using_gpu: bool,
    sampler_defaults: SamplerSettings,
    chimera_map_cache: Mutex<Option<(u64, Arc<ChimeraBridgeResources>)>>,
}

#[cfg(feature = "gguf-llama-cpu")]
struct ChimeraBridge<'a> {
    model: &'a KeimModel,
    state: &'a mut KeimState,
    role: usize,
}

#[cfg(feature = "gguf-llama-cpu")]
#[derive(Clone)]
enum ChimeraTokenTarget {
    UniversalInput {
        token: UniversalInputToken,
        keim_text_ids: Vec<usize>,
    },
    Unused,
}

#[cfg(feature = "gguf-llama-cpu")]
struct ChimeraBridgeResources {
    token_map: Vec<ChimeraTokenTarget>,
    model_token_inputs: Vec<Option<Vec<f32>>>,
    model_token_outputs: Vec<Option<Vec<f32>>>,
    vocab_matches: usize,
    mapped_pieces: usize,
    unused_tokens: usize,
    typed_special_tokens: usize,
    projected_text_tokens: usize,
    tuning_input_cosine: f64,
    tuning_output_cosine: f64,
    alignment_tuning_samples: usize,
    diagnostics: String,
}

#[cfg(feature = "gguf-llama-cpu")]
struct ActiveChimeraBridge {
    resources: Arc<ChimeraBridgeResources>,
    next_logits: Vec<f32>,
    next_hidden: Vec<f32>,
    steps: usize,
    fused_steps: usize,
    generated_tokens: usize,
    eog_tokens_stepped: usize,
    jepa_prompt_steps: usize,
    jepa_generated_steps: usize,
    jepa_eog_steps: usize,
    ttt_prompt_steps: usize,
    ttt_generated_steps: usize,
    ttt_eog_steps: usize,
}

#[cfg(feature = "gguf-llama-cpu")]
fn step_common_gguf_target(
    model: &KeimModel,
    state: &mut KeimState,
    target: &ChimeraTokenTarget,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    match target {
        ChimeraTokenTarget::UniversalInput { token, .. } => {
            model.step_common_input_with_hidden(state, token)
        }
        ChimeraTokenTarget::Unused => Err("GGUF token is explicitly marked Unused".into()),
    }
}

#[cfg(feature = "gguf-llama-cpu")]
impl LlamaRuntime {
    fn chimera_bridge_resources(
        &self,
        vocab: &llama_cpp_2::vocab::LlamaVocab<'_>,
        tokenizer: &crate::tokenizer::BpeTokenizer,
        model: &KeimModel,
        role: usize,
    ) -> Result<Arc<ChimeraBridgeResources>, String> {
        use llama_cpp_2::token_type::LlamaTokenAttr;
        use std::hash::{Hash, Hasher};

        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.artifact_fingerprint.hash(&mut hasher);
        model.cfg.seed.hash(&mut hasher);
        model.cfg.hidden.hash(&mut hasher);
        model.cfg.vocab.hash(&mut hasher);
        role.hash(&mut hasher);
        tokenizer.vocabulary().hash(&mut hasher);
        tokenizer.base_vocabulary_size().hash(&mut hasher);
        tokenizer.merges().hash(&mut hasher);
        for parameter in &model.params {
            parameter.to_bits().hash(&mut hasher);
        }
        let cache_key = hasher.finish();
        let mut cache = self
            .chimera_map_cache
            .lock()
            .map_err(|_| "Chimera token-map cache lock poisoned".to_string())?;
        if let Some((cached_key, resources)) = cache.as_ref() {
            if *cached_key == cache_key {
                return Ok(Arc::clone(resources));
            }
        }

        let source = crate::model_file::open_model(
            self.model_path
                .to_str()
                .ok_or("GGUF model path is not valid UTF-8")?,
        )?;
        let embedding = source
            .tensors
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .ok_or("GGUF has no token_embd.weight tensor for typed Chimera alignment")?;
        if embedding.shape.len() < 2 {
            return Err("GGUF token_embd.weight is not a row-major matrix".into());
        }
        let source_vocab = embedding.shape[0];
        let source_dim = embedding.shape[1..].iter().product::<usize>();
        let model_fingerprint = self.artifact_fingerprint ^ (cache_key.rotate_left(17));
        let mut token_map = vec![None; vocab.n_tokens().max(0) as usize];
        let mut model_token_ids = Vec::new();
        let mut special_ids = Vec::new();
        let mut anchor_candidates: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
        let mut exact_matches = 0usize;
        let mut mapped_pieces = 0usize;
        let mut unused_tokens = 0usize;
        let mut diagnostics = Vec::new();
        let mut tokenizer_fingerprint = std::collections::hash_map::DefaultHasher::new();
        let anchor_stride = (token_map.len() / MAX_ALIGNMENT_ANCHORS).max(1);

        for llama_token in vocab.tokens() {
            let llama_id = usize::try_from(llama_token.0)
                .map_err(|_| format!("negative llama.cpp token ID {}", llama_token.0))?;
            if llama_id >= token_map.len() || llama_id >= source_vocab {
                return Err(format!(
                    "llama.cpp token ID {llama_id} is outside GGUF embedding rows ({source_vocab})"
                ));
            }
            let attributes = vocab.attr(llama_token);
            let is_unused = attributes.contains(LlamaTokenAttr::Unused);
            let is_control = vocab.is_control(llama_token);
            let is_eog = vocab.is_eog(llama_token);
            let piece = vocab.token_to_piece(llama_token, true, None);
            llama_id.hash(&mut tokenizer_fingerprint);
            piece.hash(&mut tokenizer_fingerprint);
            is_control.hash(&mut tokenizer_fingerprint);
            is_eog.hash(&mut tokenizer_fingerprint);
            is_unused.hash(&mut tokenizer_fingerprint);

            if is_unused && (is_control || is_eog) {
                return Err(format!(
                    "GGUF token {llama_id} is both Unused and an active control/EOG token"
                ));
            }
            let target = if is_unused {
                unused_tokens += 1;
                ChimeraTokenTarget::Unused
            } else if is_control || is_eog {
                let kind = match (is_control, is_eog) {
                    (true, true) => ModelSpecialKind::ControlAndEndOfGeneration,
                    (true, false) => ModelSpecialKind::Control,
                    (false, true) => ModelSpecialKind::EndOfGeneration,
                    (false, false) => unreachable!(),
                };
                special_ids.push(llama_id);
                ChimeraTokenTarget::UniversalInput {
                    token: UniversalInputToken::ModelSpecial(ModelSpecialToken {
                        model_fingerprint,
                        token_id: u32::try_from(llama_id)
                            .map_err(|_| "GGUF token ID does not fit typed-token identity")?,
                        kind,
                    }),
                    keim_text_ids: Vec::new(),
                }
            } else {
                let keim_ids = std::str::from_utf8(&piece)
                    .ok()
                    .filter(|text| !text.is_empty())
                    .and_then(|text| encode_common_text_for_chimera(tokenizer, text).ok());
                if let Some(keim_ids) = keim_ids.filter(|ids| !ids.is_empty() && !ids.contains(&0))
                {
                    let text = std::str::from_utf8(&piece).expect("validated UTF-8 above");
                    mapped_pieces += 1;
                    if keim_ids.len() == 1
                        && tokenizer
                            .vocabulary()
                            .get(keim_ids[0])
                            .is_some_and(|keim_piece| keim_piece == text)
                    {
                        exact_matches += 1;
                    }
                    if should_select_alignment_anchor(
                        anchor_candidates.len(),
                        llama_id,
                        anchor_stride,
                    ) {
                        let mut input = vec![0.0; model.cfg.hidden];
                        let mut output = vec![0.0; model.cfg.hidden];
                        for &keim_id in &keim_ids {
                            let input_row = model
                                .token_embedding(keim_id)
                                .ok_or("Chimera shared text anchor is outside its vocabulary")?;
                            let output_row = model
                                .output_embedding(keim_id, role)
                                .ok_or("Chimera readout anchor is outside its vocabulary")?;
                            for dim in 0..model.cfg.hidden {
                                input[dim] += input_row[dim] / keim_ids.len() as f32;
                                output[dim] += output_row[dim] / keim_ids.len() as f32;
                            }
                        }
                        anchor_candidates.push((llama_id, input, output));
                    }
                    ChimeraTokenTarget::UniversalInput {
                        token: UniversalInputToken::TextBytes(piece),
                        keim_text_ids: keim_ids,
                    }
                } else {
                    model_token_ids.push(llama_id);
                    ChimeraTokenTarget::UniversalInput {
                        token: UniversalInputToken::ModelToken(ModelTokenIdentity {
                            model_fingerprint,
                            token_id: u32::try_from(llama_id)
                                .map_err(|_| "GGUF token ID does not fit model-token identity")?,
                            raw_bytes: piece,
                        }),
                        keim_text_ids: Vec::new(),
                    }
                }
            };
            token_map[llama_id] = Some(target);
        }
        let tokenizer_fingerprint = tokenizer_fingerprint.finish();
        let model_fingerprint = model_fingerprint ^ tokenizer_fingerprint;
        for target in token_map.iter_mut().flatten() {
            if let ChimeraTokenTarget::UniversalInput {
                token: UniversalInputToken::ModelSpecial(identity),
                ..
            } = target
            {
                identity.model_fingerprint = model_fingerprint;
            } else if let ChimeraTokenTarget::UniversalInput {
                token: UniversalInputToken::ModelToken(identity),
                ..
            } = target
            {
                identity.model_fingerprint = model_fingerprint;
            }
        }
        for (id, entry) in token_map.iter().enumerate() {
            if entry.is_none() {
                return Err(format!(
                    "llama.cpp active vocabulary ID {id} is not represented by the typed Chimera map"
                ));
            }
        }
        if anchor_candidates.len() < 64 {
            return Err(format!(
                "typed source-embedding alignment found only {} shared ordinary-text anchors; at least 64 are required",
                anchor_candidates.len()
            ));
        }

        let mut row_ids = special_ids.clone();
        row_ids.extend(model_token_ids.iter().copied());
        row_ids.extend(anchor_candidates.iter().map(|(id, _, _)| *id));
        row_ids.sort_unstable();
        row_ids.dedup();
        let source_rows = crate::model_file::read_tensor_rows(embedding, &row_ids)?;
        let source_rows = source_rows
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>();
        let training_pairs = anchor_candidates
            .iter()
            .map(|(id, input, output)| {
                let source = source_rows.get(id).ok_or_else(|| {
                    format!("selected GGUF source embedding row {id} was not decoded")
                })?;
                if source.len() != source_dim {
                    return Err(format!(
                        "GGUF source row {id} has {} values; expected {source_dim}",
                        source.len()
                    ));
                }
                Ok(SourceEmbeddingPair {
                    source: source.clone(),
                    chimera_input: input.clone(),
                    chimera_output: output.clone(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let alignment =
            ModelEmbeddingAlignment::fit_tuning_ridge_only(model_fingerprint, &training_pairs)?;
        let mut model_token_inputs = vec![None; token_map.len()];
        let mut model_token_outputs = vec![None; token_map.len()];
        for id in special_ids.iter().chain(&model_token_ids).copied() {
            let source_row = source_rows
                .get(&id)
                .ok_or_else(|| format!("GGUF aligned-token source row {id} was not decoded"))?;
            let target = token_map[id]
                .as_ref()
                .ok_or_else(|| format!("aligned token ID {id} is missing from the token map"))?;
            let (input, output) = match target {
                ChimeraTokenTarget::UniversalInput {
                    token: UniversalInputToken::ModelSpecial(identity),
                    ..
                } => alignment
                    .input_output_for_special(identity, source_row)
                    .ok_or_else(|| format!("typed special token {id} could not be projected"))?,
                ChimeraTokenTarget::UniversalInput {
                    token: UniversalInputToken::ModelToken(identity),
                    ..
                } => alignment
                    .input_output_for_model_token(identity, source_row)
                    .ok_or_else(|| format!("opaque model token {id} could not be projected"))?,
                _ => return Err(format!("aligned token ID {id} lost its typed identity")),
            };
            model_token_inputs[id] = Some(input);
            model_token_outputs[id] = Some(output);
            if model_token_inputs[id]
                .as_ref()
                .map_or(true, |row| row.len() != model.cfg.hidden)
                || model_token_outputs[id]
                    .as_ref()
                    .map_or(true, |row| row.len() != model.cfg.hidden)
            {
                return Err(format!(
                    "typed token {id} could not be projected into both Chimera spaces"
                ));
            }
        }
        diagnostics.push(format!(
            "typed_specials={}, projected_opaque_text={}, tuning_anchors={}, source_embedding_dim={source_dim}, tuning_fit_input_cosine={:.4}, tuning_fit_output_cosine={:.4}; semantic status blocked",
            special_ids.len(),
            model_token_ids.len(),
            alignment.metrics.tuning_samples,
            alignment.metrics.tuning_input_cosine,
            alignment.metrics.tuning_output_cosine
        ));
        let typed_special_tokens = special_ids.len();
        let projected_text_tokens = model_token_ids.len();
        let resources = Arc::new(ChimeraBridgeResources {
            token_map: token_map.into_iter().map(Option::unwrap).collect(),
            model_token_inputs,
            model_token_outputs,
            vocab_matches: exact_matches,
            mapped_pieces,
            unused_tokens,
            typed_special_tokens,
            projected_text_tokens,
            tuning_input_cosine: alignment.metrics.tuning_input_cosine,
            tuning_output_cosine: alignment.metrics.tuning_output_cosine,
            alignment_tuning_samples: alignment.metrics.tuning_samples,
            diagnostics: diagnostics.join("; "),
        });
        *cache = Some((cache_key, Arc::clone(&resources)));
        Ok(resources)
    }

    fn generate(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) -> Result<InferenceOutput, String> {
        self.generate_inner(
            messages,
            Some(max_tokens),
            self.context_size,
            temperature,
            top_p,
            1234,
            None,
        )
    }

    fn generate_with_chimera(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        model: &KeimModel,
        state: &mut KeimState,
        role: usize,
    ) -> Result<InferenceOutput, String> {
        self.generate_inner(
            messages,
            Some(max_tokens),
            self.context_size,
            temperature,
            top_p,
            1234,
            Some(ChimeraBridge { model, state, role }),
        )
    }

    fn generate_with_chimera_controls(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        requested_context_size: usize,
        temperature: f32,
        top_p: f32,
        model: &KeimModel,
        state: &mut KeimState,
        role: usize,
    ) -> Result<InferenceOutput, String> {
        self.generate_inner(
            messages,
            max_tokens,
            requested_context_size,
            temperature,
            top_p,
            1234,
            Some(ChimeraBridge { model, state, role }),
        )
    }

    fn generate_with_chimera_controls_seeded(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        requested_context_size: usize,
        temperature: f32,
        top_p: f32,
        model: &KeimModel,
        state: &mut KeimState,
        role: usize,
        sampler_seed: u32,
    ) -> Result<InferenceOutput, String> {
        self.generate_inner(
            messages,
            max_tokens,
            requested_context_size,
            temperature,
            top_p,
            sampler_seed,
            Some(ChimeraBridge { model, state, role }),
        )
    }

    #[cfg(feature = "gguf-llama-mtmd")]
    fn generate_vision(
        &self,
        prompt: &str,
        image_buffers: &[Vec<u8>],
        mmproj_path: &str,
        max_tokens: usize,
    ) -> Result<String, String> {
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::model::LlamaChatMessage;
        use llama_cpp_2::mtmd::{
            mtmd_default_marker, MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText,
        };
        use llama_cpp_2::sampling::LlamaSampler;
        use std::ffi::CString;
        use std::num::NonZeroU32;

        if image_buffers.is_empty() || image_buffers.len() > 8 {
            return Err("local vision accepts 1..=8 images per request".into());
        }
        if mmproj_path.trim().is_empty() {
            return Err("local GGUF vision requires the matching mmproj file".into());
        }
        let backend = llama_backend()?;
        let mut mtmd_params = MtmdContextParams::default();
        mtmd_params.use_gpu = self.using_gpu;
        mtmd_params.print_timings = false;
        mtmd_params.n_threads = 4;
        mtmd_params.media_marker = CString::new(mtmd_default_marker())
            .map_err(|error| format!("invalid MTMD image marker: {error}"))?;
        let mut mtmd = MtmdContext::init_from_file(mmproj_path, &self.model, &mtmd_params)
            .map_err(|error| format!("could not load selected mmproj: {error}"))?;
        if !mtmd.support_vision() {
            return Err("selected mmproj does not support vision".into());
        }
        let bitmaps = image_buffers
            .iter()
            .map(|bytes| MtmdBitmap::from_buffer(&mtmd, bytes, false)
                .map_err(|error| format!("could not decode image for MTMD: {error}")))
            .collect::<Result<Vec<_>, _>>()?;
        let image_refs: Vec<_> = bitmaps.iter().collect();
        let marker = mtmd_default_marker();
        let mut user_text = prompt.to_string();
        for _ in 0..image_refs.len() {
            user_text.push('\n');
            user_text.push_str(marker);
        }
        let chat = vec![LlamaChatMessage::new("user".to_string(), user_text)
            .map_err(|error| format!("invalid vision chat message: {error}"))?];
        let template = self.model.chat_template(None)
            .map_err(|error| format!("GGUF has no usable chat template: {error}"))?;
        let rendered = self.model.apply_chat_template(&template, &chat, true)
            .map_err(|error| format!("could not render GGUF vision prompt: {error}"))?;
        let chunks = mtmd.tokenize(MtmdInputText {
            text: rendered,
            add_special: true,
            parse_special: true,
        }, &image_refs).map_err(|error| format!("MTMD image tokenization failed: {error}"))?;
        let context_size = self.context_size.clamp(512, 8192);
        let context_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(context_size as u32))
            .with_n_batch(512)
            .with_n_ubatch(256);
        let mut context = self.model.new_context(backend, context_params)
            .map_err(|error| format!("could not create local vision context: {error}"))?;
        let mut position = chunks.eval_chunks(&mut mtmd, &mut context, 0, 0, 512, true)
            .map_err(|error| format!("MTMD image evaluation failed: {error}"))?;
        let vocab = self.model.vocab();
        let mut sampler = LlamaSampler::chain_simple(vec![
            LlamaSampler::top_p(0.9, 1),
            LlamaSampler::temp(0.2),
            LlamaSampler::dist(1234),
        ]);
        let mut output = Vec::new();
        for _ in 0..max_tokens.clamp(1, 1024) {
            let mut candidates = context.token_data_array();
            sampler.apply(&mut candidates);
            let token = candidates.selected_token().ok_or("MTMD vision sampler selected no token")?;
            sampler.accept(token);
            if vocab.is_eog(token) { break; }
            output.extend_from_slice(&vocab.token_to_piece(token, false, None));
            let mut batch = LlamaBatch::new(1, 1);
            batch.add(token, position, &[0], true)
                .map_err(|error| format!("could not queue local vision token: {error}"))?;
            context.decode(&mut batch)
                .map_err(|error| format!("local vision decode failed: {error}"))?;
            position = position.saturating_add(1);
        }
        let answer = String::from_utf8_lossy(&output).trim().to_string();
        if answer.is_empty() { Err("local vision model returned an empty answer".into()) } else { Ok(answer) }
    }

    fn generate_inner(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        requested_context_size: usize,
        temperature: f32,
        top_p: f32,
        sampler_seed: u32,
        mut chimera: Option<ChimeraBridge<'_>>,
    ) -> Result<InferenceOutput, String> {
        use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::model::LlamaChatMessage;
        use llama_cpp_2::sampling::LlamaSampler;
        use std::num::NonZeroU32;

        let started = Instant::now();
        let backend = llama_backend()?;
        let chat = messages
            .iter()
            .map(|message| {
                LlamaChatMessage::new(message.role.clone(), message.content.clone())
                    .map_err(|error| format!("invalid llama.cpp chat message: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let template = self
            .model
            .chat_template(None)
            .map_err(|error| format!("GGUF has no usable llama.cpp chat template: {error}"))?;
        let prompt = self
            .model
            .apply_chat_template(&template, &chat, true)
            .map_err(|error| {
                format!("llama.cpp could not apply the GGUF chat template: {error}")
            })?;
        let vocab = self.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
        if tokens.is_empty() {
            return Err("the model chat template produced an empty prompt".into());
        }
        let max_tokens = max_tokens.map(|limit| limit.clamp(1, 4096));
        let requested_context_size = requested_context_size.clamp(256, 32_768);
        let context_size = effective_context_size(requested_context_size, self.context_size);
        let context_overlap_tokens = rolling_overlap_tokens(context_size);
        let prompt_tokens_truncated = tokens.len().saturating_sub(context_size);
        let mut native_window_tokens = tokens[tokens.len().saturating_sub(context_size)..].to_vec();
        let n_ctx = u32::try_from(context_size)
            .map_err(|_| "configured context does not fit llama.cpp's u32 size".to_string())?;
        let batch_tokens = context_size.min(native_window_tokens.len().max(256));
        let microbatch_tokens = batch_tokens.min(if self.using_gpu { 512 } else { 256 });
        let (decode_threads, batch_threads) = auto_thread_counts(self.using_gpu);
        let base_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(batch_tokens as u32)
            .with_n_ubatch(microbatch_tokens as u32)
            .with_n_threads(decode_threads as i32)
            .with_n_threads_batch(batch_threads as i32);
        let q4_params = base_params
            .clone()
            .with_type_k(KvCacheType::Q4_0)
            .with_type_v(KvCacheType::Q4_0);
        let (mut context, context_params, kv_cache_k, kv_cache_v, kv_cache_status) = match self
            .model
            .new_context(backend, q4_params.clone())
        {
            Ok(context) => (
                context,
                q4_params,
                "Q4_0".to_string(),
                "Q4_0".to_string(),
                "Q4_0 K/V context created successfully".to_string(),
            ),
            Err(q4_error) => {
                let fallback_params = base_params
                    .clone()
                    .with_type_k(KvCacheType::F16)
                    .with_type_v(KvCacheType::F16);
                match self.model.new_context(backend, fallback_params.clone()) {
                        Ok(context) => (
                            context,
                            fallback_params,
                            "F16".to_string(),
                            "F16".to_string(),
                            format!(
                                "Q4_0 K/V rejected during context creation; F16/F16 fallback used: {q4_error}"
                            ),
                        ),
                        Err(fallback_error) => {
                            return Err(format!(
                                "llama.cpp context creation failed for Q4_0 K/V ({q4_error}) and F16/F16 fallback ({fallback_error})"
                            ));
                        }
                }
            }
        };
        let mut batch = LlamaBatch::new(batch_tokens, 1);
        batch
            .add_sequence(&native_window_tokens, 0, false)
            .map_err(|error| format!("could not queue GGUF prompt tokens: {error}"))?;
        context
            .decode(&mut batch)
            .map_err(|error| format!("llama.cpp prompt decode failed: {error}"))?;

        let mut active_chimera = if let Some(bridge) = chimera.as_mut() {
            let tokenizer = bridge
                .model
                .tokenizer
                .as_ref()
                .ok_or("Chimera bridge requires a Keim checkpoint with a BPE tokenizer")?;
            let resources =
                self.chimera_bridge_resources(&vocab, tokenizer, bridge.model, bridge.role)?;
            if resources.mapped_pieces
                + resources.projected_text_tokens
                + resources.unused_tokens
                + resources.typed_special_tokens
                != resources.token_map.len()
            {
                return Err(format!(
                    "the typed Chimera map covers {} shared-BPE text pieces, {} projected opaque text tokens, {} control/EOG IDs, and {} explicit Unused IDs for {} GGUF tokens; active-token mapping must be complete; {}",
                    resources.mapped_pieces,
                    resources.projected_text_tokens,
                    resources.typed_special_tokens,
                    resources.unused_tokens,
                    resources.token_map.len(),
                    resources.diagnostics
                ));
            }
            if resources.typed_special_tokens == 0 {
                return Err(format!(
                    "the GGUF vocabulary exposes no typed control/EOG IDs for Chimera alignment; {}",
                    resources.diagnostics
                ));
            }
            let mut next_logits = Vec::new();
            let mut next_hidden = Vec::new();
            let jepa_steps_before_prompt = bridge.state.jepa_steps();
            let ttt_steps_before_prompt = bridge.state.ttt_e2e_steps();
            for token in &tokens {
                let id = usize::try_from(token.0)
                    .map_err(|_| "llama.cpp prompt contains a negative token ID")?;
                match resources
                    .token_map
                    .get(id)
                    .ok_or_else(|| format!("prompt token {id} is outside the typed Chimera map"))?
                {
                    ChimeraTokenTarget::UniversalInput { .. } => {
                        (next_logits, next_hidden) = step_common_gguf_target(
                            bridge.model,
                            bridge.state,
                            resources.token_map.get(id).expect("validated token index"),
                        )?;
                    }
                    ChimeraTokenTarget::Unused => {
                        return Err(format!(
                            "the rendered prompt contains GGUF token {id}, explicitly marked Unused"
                        ));
                    }
                }
            }
            let jepa_prompt_steps = bridge
                .state
                .jepa_steps()
                .saturating_sub(jepa_steps_before_prompt)
                as usize;
            let ttt_prompt_steps = bridge
                .state
                .ttt_e2e_steps()
                .saturating_sub(ttt_steps_before_prompt)
                as usize;
            Some(ActiveChimeraBridge {
                resources: Arc::clone(&resources),
                next_logits,
                next_hidden,
                steps: tokens.len(),
                fused_steps: 0,
                generated_tokens: 0,
                eog_tokens_stepped: 0,
                jepa_prompt_steps,
                jepa_generated_steps: 0,
                jepa_eog_steps: 0,
                ttt_prompt_steps,
                ttt_generated_steps: 0,
                ttt_eog_steps: 0,
            })
        } else {
            None
        };

        // API callers use non-finite values only for omitted controls; finite
        // temperature/top-p values remain explicit user overrides.
        let mut sampling = self.sampler_defaults.clone();
        let has_temperature_override = temperature.is_finite();
        let has_top_p_override = top_p.is_finite();
        if has_temperature_override {
            sampling.temperature = temperature.clamp(0.0, 2.0);
        }
        if has_top_p_override {
            sampling.top_p = top_p.clamp(0.01, 1.0);
        }
        let mut sampler_chain = vec![LlamaSampler::penalties(
            self.model.n_vocab(),
            sampling.repeat_last_n,
            sampling.repeat_penalty,
            sampling.frequency_penalty,
            sampling.presence_penalty,
        )];
        if let Some(top_k) = sampling.top_k.filter(|top_k| *top_k > 0) {
            sampler_chain.push(LlamaSampler::top_k(top_k));
        }
        if let Some(typical_p) = sampling.typical_p.filter(|value| *value < 1.0) {
            sampler_chain.push(LlamaSampler::typical(typical_p, 1));
        }
        sampler_chain.push(LlamaSampler::top_p(sampling.top_p, 1));
        if let Some(min_p) = sampling.min_p.filter(|value| *value > 0.0) {
            sampler_chain.push(LlamaSampler::min_p(min_p, 1));
        }
        sampler_chain.push(LlamaSampler::temp(sampling.temperature));
        sampler_chain.push(LlamaSampler::dist(sampler_seed));
        let mut sampler = LlamaSampler::chain_simple(sampler_chain);
        let mut explicit_overrides = Vec::new();
        if has_temperature_override {
            explicit_overrides.push("temperature");
        }
        if has_top_p_override {
            explicit_overrides.push("top-p");
        }
        let sampling_source = if explicit_overrides.is_empty() {
            sampling.source.clone()
        } else {
            format!(
                "{}; request overrides {}",
                sampling.source,
                explicit_overrides.join(" and ")
            )
        };
        let mut output = Vec::new();
        let mut completion_tokens = 0usize;
        let mut sampled_tokens = 0usize;
        let mut stopped_by_eog = false;
        let mut context_window_rolls = 0usize;
        let mut context_tokens_dropped = 0usize;
        let mut position = i32::try_from(native_window_tokens.len())
            .map_err(|_| "prompt token count exceeds llama.cpp position range".to_string())?;
        loop {
            if max_tokens.is_some_and(|limit| sampled_tokens >= limit) {
                break;
            }
            let mut candidates = context.token_data_array();
            if let Some(active) = active_chimera.as_mut() {
                let changed = apply_chimera_logit_bias(
                    &mut candidates,
                    &active.next_logits,
                    &active.next_hidden,
                    &active.resources,
                    CHIMERA_LOGIT_STRENGTH,
                );
                if changed == 0 {
                    return Err(format!(
                        "Chimera could not change every candidate decision at generated token {}",
                        active.generated_tokens + 1
                    ));
                }
                active.fused_steps += 1;
            }
            sampler.apply(&mut candidates);
            let token = candidates
                .selected_token()
                .ok_or("llama.cpp sampler did not select a token")?;
            sampler.accept(token);
            sampled_tokens = sampled_tokens.saturating_add(1);
            let token_is_eog = vocab.is_eog(token);
            if let (Some(bridge), Some(active)) = (chimera.as_mut(), active_chimera.as_mut()) {
                let jepa_steps_before_token = bridge.state.jepa_steps();
                let ttt_steps_before_token = bridge.state.ttt_e2e_steps();
                let llama_id = usize::try_from(token.0)
                    .map_err(|_| "llama.cpp selected a negative token ID".to_string())?;
                match active.resources.token_map.get(llama_id).ok_or_else(|| {
                    format!("selected GGUF token {llama_id} is outside Chimera map")
                })? {
                    ChimeraTokenTarget::UniversalInput { token, .. } => {
                        let _ = token;
                        (active.next_logits, active.next_hidden) = step_common_gguf_target(
                            bridge.model,
                            bridge.state,
                            active
                                .resources
                                .token_map
                                .get(llama_id)
                                .expect("validated token index"),
                        )?;
                    }
                    ChimeraTokenTarget::Unused => {
                        return Err(format!(
                            "llama.cpp selected token {llama_id}, explicitly marked Unused"
                        ));
                    }
                }
                active.steps += 1;
                active.generated_tokens += 1;
                let token_jepa_steps = bridge
                    .state
                    .jepa_steps()
                    .saturating_sub(jepa_steps_before_token)
                    as usize;
                active.jepa_generated_steps += token_jepa_steps;
                let token_ttt_steps = bridge
                    .state
                    .ttt_e2e_steps()
                    .saturating_sub(ttt_steps_before_token)
                    as usize;
                active.ttt_generated_steps += token_ttt_steps;
                if token_is_eog {
                    active.jepa_eog_steps += token_jepa_steps;
                    active.ttt_eog_steps += token_ttt_steps;
                }
            }
            if token_is_eog {
                if let Some(active) = active_chimera.as_mut() {
                    active.eog_tokens_stepped += 1;
                }
                stopped_by_eog = true;
                break;
            }
            let piece = vocab.token_to_piece(token, false, None);
            output.extend_from_slice(&piece);
            completion_tokens += 1;
            if max_tokens.map_or(true, |limit| sampled_tokens < limit) {
                native_window_tokens.push(token);
                if native_window_tokens.len() > context_size {
                    let keep_tokens = (context_overlap_tokens + 1).min(context_size);
                    let drop_tokens = native_window_tokens.len().saturating_sub(keep_tokens);
                    native_window_tokens.drain(..drop_tokens);
                    context_tokens_dropped = context_tokens_dropped.saturating_add(drop_tokens);
                    context_window_rolls = context_window_rolls.saturating_add(1);
                    drop(context);
                    context = self
                        .model
                        .new_context(backend, context_params.clone())
                        .map_err(|error| {
                            format!(
                                "could not recreate llama.cpp context for rolling window: {error}"
                            )
                        })?;
                    batch.clear();
                    batch
                        .add_sequence(&native_window_tokens, 0, false)
                        .map_err(|error| {
                            format!("could not queue retained rolling-window tokens: {error}")
                        })?;
                    context.decode(&mut batch).map_err(|error| {
                        format!("llama.cpp rolling-window prefill failed: {error}")
                    })?;
                    position = i32::try_from(native_window_tokens.len()).map_err(|_| {
                        "rolling-window token count exceeds llama.cpp position range".to_string()
                    })?;
                } else {
                    batch.clear();
                    batch
                        .add(token, position, &[0], true)
                        .map_err(|error| format!("could not queue generated token: {error}"))?;
                    position += 1;
                    context
                        .decode(&mut batch)
                        .map_err(|error| format!("llama.cpp token decode failed: {error}"))?;
                }
            }
        }
        let (
            chimera_steps,
            chimera_fused_steps,
            chimera_generated_tokens,
            chimera_eog_tokens_stepped,
            chimera_jepa_prompt_steps,
            chimera_jepa_generated_steps,
            chimera_jepa_eog_steps,
            chimera_ttt_prompt_steps,
            chimera_ttt_generated_steps,
            chimera_ttt_eog_steps,
            chimera_vocab_matches,
            chimera_mapped_pieces,
            chimera_unused_tokens,
            chimera_vocab_size,
            chimera_typed_token_projection_verified,
            chimera_semantic_alignment_verified,
            chimera_typed_special_tokens,
            chimera_projected_text_tokens,
            chimera_tuning_input_cosine,
            chimera_tuning_output_cosine,
            chimera_alignment_tuning_samples,
        ) = active_chimera
            .map(|active| {
                (
                    active.steps,
                    active.fused_steps,
                    active.generated_tokens,
                    active.eog_tokens_stepped,
                    active.jepa_prompt_steps,
                    active.jepa_generated_steps,
                    active.jepa_eog_steps,
                    active.ttt_prompt_steps,
                    active.ttt_generated_steps,
                    active.ttt_eog_steps,
                    active.resources.vocab_matches,
                    active.resources.mapped_pieces,
                    active.resources.unused_tokens,
                    active.resources.token_map.len(),
                    active.resources.typed_special_tokens > 0
                        && active.resources.alignment_tuning_samples > 0
                        && active.resources.tuning_input_cosine.is_finite()
                        && active.resources.tuning_output_cosine.is_finite(),
                    false,
                    active.resources.typed_special_tokens,
                    active.resources.projected_text_tokens,
                    active.resources.tuning_input_cosine,
                    active.resources.tuning_output_cosine,
                    active.resources.alignment_tuning_samples,
                )
            })
            .unwrap_or((
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, false, 0, 0, 0.0, 0.0, 0,
            ));
        if chimera.is_some() && chimera_fused_steps != chimera_generated_tokens {
            return Err("Chimera candidate-fusion count did not match sampled GGUF tokens".into());
        }
        if chimera.is_some() && !chimera_typed_token_projection_verified {
            return Err(
                "typed Chimera source rows did not produce finite tuning-fit projections".into(),
            );
        }
        Ok(InferenceOutput {
            text: String::from_utf8_lossy(&output).into_owned(),
            prompt_tokens: tokens.len(),
            completion_tokens,
            finish_reason: gguf_finish_reason(stopped_by_eog),
            elapsed_ms: started.elapsed().as_millis(),
            chimera_steps,
            chimera_fused_steps,
            chimera_generated_tokens,
            chimera_eog_tokens_stepped,
            chimera_jepa_prompt_steps,
            chimera_jepa_generated_steps,
            chimera_jepa_eog_steps,
            chimera_ttt_prompt_steps,
            chimera_ttt_generated_steps,
            chimera_ttt_eog_steps,
            chimera_vocab_matches,
            chimera_mapped_pieces,
            chimera_unused_tokens,
            chimera_vocab_size,
            chimera_typed_token_projection_verified,
            chimera_semantic_alignment_verified,
            chimera_typed_special_tokens,
            chimera_projected_text_tokens,
            chimera_tuning_input_cosine,
            chimera_tuning_output_cosine,
            chimera_alignment_tuning_samples,
            chimera_alignment_fit_method: if chimera_alignment_tuning_samples > 0 {
                CHIMERA_ALIGNMENT_FIT_METHOD
            } else {
                "not-run"
            },
            chimera_alignment_evaluation_mode: CHIMERA_ALIGNMENT_EVALUATION_MODE,
            chimera_semantic_alignment_status: CHIMERA_SEMANTIC_ALIGNMENT_BLOCKED_STATUS,
            settings: InferenceSettings {
                requested_context_tokens: requested_context_size,
                context_tokens: context_size,
                rolling_window: true,
                context_overlap_tokens,
                context_window_rolls,
                context_tokens_dropped,
                prompt_tokens_truncated,
                batch_tokens,
                microbatch_tokens,
                decode_threads,
                batch_threads,
                device: if self.using_gpu {
                    "llama.cpp GPU offload".to_string()
                } else {
                    "llama.cpp CPU".to_string()
                },
                kv_cache_k,
                kv_cache_v,
                kv_cache_status,
                sampling_source,
            },
        })
    }
}

#[cfg(feature = "gguf-llama-cpu")]
fn apply_chimera_logit_bias(
    candidates: &mut llama_cpp_2::token::data_array::LlamaTokenDataArray,
    chimera_logits: &[f32],
    chimera_hidden: &[f32],
    resources: &ChimeraBridgeResources,
    strength: f32,
) -> usize {
    let Some(scores) = candidates
        .data
        .iter()
        .map(|candidate| {
            let llama_id = usize::try_from(candidate.id().0).ok()?;
            let target = resources.token_map.get(llama_id)?;
            let score = match target {
                ChimeraTokenTarget::UniversalInput {
                    token: UniversalInputToken::TextBytes(_piece_bytes),
                    keim_text_ids: keim_ids,
                } => {
                    if keim_ids.is_empty() {
                        return Some(None);
                    }
                    let mut sum = 0.0f32;
                    for keim_id in keim_ids {
                        let value = *chimera_logits.get(*keim_id)?;
                        if !value.is_finite() {
                            return None;
                        }
                        sum += value;
                    }
                    sum / keim_ids.len() as f32
                }
                ChimeraTokenTarget::UniversalInput {
                    token: UniversalInputToken::ModelSpecial(_)
                        | UniversalInputToken::ModelToken(_),
                    ..
                } => {
                    let row = resources.model_token_outputs.get(llama_id)?.as_ref()?;
                    if row.len() != chimera_hidden.len() {
                        return None;
                    }
                    row.iter()
                        .zip(chimera_hidden)
                        .map(|(weight, hidden)| weight * hidden)
                        .sum::<f32>()
                }
                ChimeraTokenTarget::Unused => return Some(None),
            };
            score.is_finite().then_some(Some(score))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return 0;
    };
    for (candidate, score) in candidates.data.iter_mut().zip(scores.iter()) {
        if score.is_none() {
            candidate.set_logit(f32::NEG_INFINITY);
        }
    }
    let matched = scores.iter().flatten().copied().collect::<Vec<_>>();
    if matched.len() < 2 {
        return 0;
    }
    let mean = matched.iter().sum::<f32>() / matched.len() as f32;
    let variance = matched
        .iter()
        .map(|score| (score - mean).powi(2))
        .sum::<f32>()
        / matched.len() as f32;
    let standard_deviation = variance.sqrt();
    if !standard_deviation.is_finite() || standard_deviation <= 1e-6 {
        return 0;
    }

    let mut applied = 0;
    for (candidate, score) in candidates.data.iter_mut().zip(scores) {
        let Some(score) = score else { continue };
        let normalized = ((score - mean) / standard_deviation).clamp(-3.0, 3.0);
        if normalized.abs() > 1e-6 {
            candidate.set_logit(candidate.logit() + strength * normalized);
            applied += 1;
        }
    }
    applied
}

impl std::fmt::Debug for GgufRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufRuntime")
            .field("model_path", &self.model_path)
            .field("architecture", &self.architecture)
            .field("model_name", &self.model_name)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "gguf-llama-cpu")]
fn load_llama_cpu(
    path: &Path,
    requested_context_size: usize,
    model_size_bytes: u64,
    sampler_defaults: &SamplerSettings,
) -> Result<InferenceEngine, String> {
    let backend = llama_backend()?;
    let params = llama_cpp_2::model::params::LlamaModelParams::default();
    let model = llama_cpp_2::model::LlamaModel::load_from_file(backend, path, &params)
        .map_err(|error| format!("llama.cpp CPU model load failed: {error}"))?;
    Ok(InferenceEngine::Llama(LlamaRuntime {
        model,
        model_path: path.to_path_buf(),
        artifact_fingerprint: source_artifact_fingerprint(path)?,
        context_size: auto_context_size(requested_context_size, model_size_bytes, false),
        requested_context_size: requested_context_size.clamp(256, 32_768),
        using_gpu: false,
        sampler_defaults: sampler_defaults.clone(),
        chimera_map_cache: Mutex::new(None),
    }))
}

#[cfg(not(feature = "gguf-llama-cpu"))]
fn load_llama_cpu(
    _path: &Path,
    _requested_context_size: usize,
    _model_size_bytes: u64,
    _sampler_defaults: &SamplerSettings,
) -> Result<InferenceEngine, String> {
    Err("llama.cpp CPU inference is not compiled in; enable the gguf-llama-cpu feature".into())
}

#[cfg(feature = "gguf-llama-cpu")]
fn source_artifact_fingerprint(path: &Path) -> Result<u64, String> {
    use std::hash::{Hash, Hasher};
    let metadata = std::fs::metadata(path)
        .map_err(|error| format!("cannot fingerprint GGUF {}: {error}", path.display()))?;
    let modified = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| (duration.as_secs(), duration.subsec_nanos()));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hasher);
    metadata.len().hash(&mut hasher);
    modified.hash(&mut hasher);
    Ok(hasher.finish())
}

fn llama_gpu_feature_enabled() -> bool {
    cfg!(all(
        feature = "gguf-llama-cpu",
        any(
            feature = "gguf-llama-cuda",
            feature = "gguf-llama-vulkan",
            feature = "gguf-llama-metal",
            feature = "gguf-llama-opencl",
            feature = "gguf-llama-rocm"
        )
    ))
}

#[cfg(feature = "gguf-llama-cpu")]
fn llama_backend() -> Result<&'static llama_cpp_2::llama_backend::LlamaBackend, String> {
    static BACKEND: std::sync::OnceLock<Result<llama_cpp_2::llama_backend::LlamaBackend, String>> =
        std::sync::OnceLock::new();
    match BACKEND.get_or_init(|| {
        llama_cpp_2::llama_backend::LlamaBackend::init().map_err(|error| error.to_string())
    }) {
        Ok(backend) => Ok(backend),
        Err(error) => Err(error.clone()),
    }
}

fn load_llama_gpu(
    path: &Path,
    requested_context_size: usize,
    model_size_bytes: u64,
    sampler_defaults: &SamplerSettings,
) -> Result<InferenceEngine, String> {
    #[cfg(all(
        feature = "gguf-llama-cpu",
        any(
            feature = "gguf-llama-cuda",
            feature = "gguf-llama-vulkan",
            feature = "gguf-llama-metal",
            feature = "gguf-llama-opencl",
            feature = "gguf-llama-rocm"
        )
    ))]
    {
        let backend = llama_backend()?;
        if !backend.supports_gpu_offload() {
            return Err(
                "llama.cpp was built with a GPU backend, but no supported GPU device is available"
                    .into(),
            );
        }
        // A layer count above common model depth requests all model layers.
        let params =
            llama_cpp_2::model::params::LlamaModelParams::default().with_n_gpu_layers(9_999);
        let model = llama_cpp_2::model::LlamaModel::load_from_file(backend, path, &params)
            .map_err(|error| format!("llama.cpp GPU model load failed: {error}"))?;
        return Ok(InferenceEngine::Llama(LlamaRuntime {
            model,
            model_path: path.to_path_buf(),
            artifact_fingerprint: source_artifact_fingerprint(path)?,
            context_size: auto_context_size(requested_context_size, model_size_bytes, true),
            requested_context_size: requested_context_size.clamp(256, 32_768),
            using_gpu: true,
            sampler_defaults: sampler_defaults.clone(),
            chimera_map_cache: Mutex::new(None),
        }));
    }
    #[cfg(not(all(
        feature = "gguf-llama-cpu",
        any(
            feature = "gguf-llama-cuda",
            feature = "gguf-llama-vulkan",
            feature = "gguf-llama-metal",
            feature = "gguf-llama-opencl",
            feature = "gguf-llama-rocm"
        )
    )))]
    {
        let _ = (
            path,
            requested_context_size,
            model_size_bytes,
            sampler_defaults,
        );
        Err("GPU inference is not compiled in; build with gguf-llama-cuda, gguf-llama-vulkan, gguf-llama-metal, gguf-llama-opencl, or gguf-llama-rocm".into())
    }
}

impl GgufRuntime {
    pub fn load(path: impl AsRef<Path>, context_size: usize) -> Result<Self, String> {
        Self::load_with_device(path, context_size, GgufDevice::Auto)
    }

    pub fn load_with_device(
        path: impl AsRef<Path>,
        context_size: usize,
        device: GgufDevice,
    ) -> Result<Self, String> {
        let path = path
            .as_ref()
            .canonicalize()
            .map_err(|e| format!("could not resolve GGUF path: {e}"))?;
        if !path.is_file() {
            return Err(format!(
                "GGUF model is not a regular file: {}",
                path.display()
            ));
        }
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            return Err(format!("expected a .gguf file, got {}", path.display()));
        }
        let info = inspect_gguf(&path)?;
        let sampler_defaults = resolve_sampler_settings(
            &info.sampler_metadata,
            nearby_generation_config(&path).as_ref(),
        );
        let architecture = info.architecture.clone().ok_or_else(|| {
            format!(
                "GGUF has no general.architecture metadata: {}",
                path.display()
            )
        })?;
        if !is_supported_architecture(&architecture) {
            return Err(format!(
                "unsupported GGUF architecture {architecture:?}; this build accepts Gemma 4, Qwen 3 and Qwen 3.5 only"
            ));
        }
        let (engine, backend_name, device_status) = match device {
            GgufDevice::Cpu => (
                load_llama_cpu(&path, context_size, info.size_bytes, &sampler_defaults)?,
                "llama.cpp".to_string(),
                "CPU inference selected; context and batch/thread settings are auto-tuned per model".to_string(),
            ),
            GgufDevice::Gpu => (
                load_llama_gpu(&path, context_size, info.size_bytes, &sampler_defaults)?,
                "llama.cpp".to_string(),
                "GPU offload requested; context and batch/thread settings are auto-tuned per model".to_string(),
            ),
            GgufDevice::Auto if llama_gpu_feature_enabled() => {
                match load_llama_gpu(&path, context_size, info.size_bytes, &sampler_defaults) {
                    Ok(engine) => (
                        engine,
                        "llama.cpp".to_string(),
                        "Automatic GPU offload active; context and batch/thread settings are auto-tuned per model".to_string(),
                    ),
                    Err(gpu_error) => (
                        load_llama_cpu(&path, context_size, info.size_bytes, &sampler_defaults)?,
                        "llama.cpp".to_string(),
                        format!("CPU fallback; llama.cpp GPU unavailable: {gpu_error}"),
                    ),
                }
            }
            GgufDevice::Auto => (
                load_llama_cpu(&path, context_size, info.size_bytes, &sampler_defaults)?,
                "llama.cpp".to_string(),
                "llama.cpp CPU selected; context and batch/thread settings are auto-tuned per model; no GPU feature is compiled".to_string(),
            ),
        };
        #[cfg(feature = "gguf-llama-cpu")]
        let max_context_size = match &engine {
            InferenceEngine::Llama(runtime) => runtime.context_size,
        };
        #[cfg(not(feature = "gguf-llama-cpu"))]
        let max_context_size = 256;
        Ok(Self {
            engine: Mutex::new(engine),
            model_path: path,
            architecture,
            model_name: info.file_name,
            source: info.source,
            quantization: info.quantization,
            backend_name,
            device_status,
            max_context_size,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn quantization(&self) -> Option<&str> {
        self.quantization.as_deref()
    }

    pub fn artifact_load_verified(&self) -> bool {
        true
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    pub fn device_status(&self) -> &str {
        &self.device_status
    }

    pub fn max_context_tokens(&self) -> usize {
        self.max_context_size
    }

    pub fn generate(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) -> Result<InferenceOutput, String> {
        if messages.is_empty() {
            return Err("at least one chat message is required".to_string());
        }
        let engine = self
            .engine
            .lock()
            .map_err(|_| "GGUF runtime lock poisoned".to_string())?;
        match &*engine {
            #[cfg(feature = "gguf-llama-cpu")]
            InferenceEngine::Llama(runtime) => {
                runtime.generate(messages, max_tokens, temperature, top_p)
            }
            #[cfg(not(feature = "gguf-llama-cpu"))]
            InferenceEngine::Unavailable => Err(
                "llama.cpp CPU inference is not compiled in; enable the gguf-llama-cpu feature"
                    .into(),
            ),
        }
    }

    pub fn generate_vision(
        &self,
        prompt: &str,
        image_buffers: &[Vec<u8>],
        mmproj_path: &str,
        max_tokens: usize,
    ) -> Result<String, String> {
        #[cfg(feature = "gguf-llama-mtmd")]
        {
            let engine = self.engine.lock().map_err(|_| "GGUF runtime lock poisoned".to_string())?;
            match &*engine {
                #[cfg(feature = "gguf-llama-cpu")]
                InferenceEngine::Llama(runtime) => runtime.generate_vision(prompt, image_buffers, mmproj_path, max_tokens),
                #[cfg(not(feature = "gguf-llama-cpu"))]
                InferenceEngine::Unavailable => Err("llama.cpp CPU inference is not compiled in".into()),
            }
        }
        #[cfg(not(feature = "gguf-llama-mtmd"))]
        {
            let _ = (prompt, image_buffers, mmproj_path, max_tokens);
            Err("local GGUF vision is unavailable in this build; enable gguf-llama-mtmd".into())
        }
    }

    pub fn generate_with_chimera(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        model: &KeimModel,
        state: &mut KeimState,
        role: usize,
    ) -> Result<InferenceOutput, String> {
        if messages.is_empty() {
            return Err("at least one chat message is required".to_string());
        }
        let engine = self
            .engine
            .lock()
            .map_err(|_| "GGUF runtime lock poisoned".to_string())?;
        match &*engine {
            #[cfg(feature = "gguf-llama-cpu")]
            InferenceEngine::Llama(runtime) => runtime.generate_with_chimera(
                messages,
                max_tokens,
                temperature,
                top_p,
                model,
                state,
                role,
            ),
            #[cfg(not(feature = "gguf-llama-cpu"))]
            InferenceEngine::Unavailable => Err(
                "llama.cpp CPU inference is not compiled in; enable the gguf-llama-cpu feature"
                    .into(),
            ),
        }
    }

    pub fn generate_with_chimera_controls(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        requested_context_tokens: usize,
        temperature: f32,
        top_p: f32,
        model: &KeimModel,
        state: &mut KeimState,
        role: usize,
    ) -> Result<InferenceOutput, String> {
        if messages.is_empty() {
            return Err("at least one chat message is required".to_string());
        }
        let engine = self
            .engine
            .lock()
            .map_err(|_| "GGUF runtime lock poisoned".to_string())?;
        match &*engine {
            #[cfg(feature = "gguf-llama-cpu")]
            InferenceEngine::Llama(runtime) => runtime.generate_with_chimera_controls(
                messages,
                max_tokens,
                requested_context_tokens,
                temperature,
                top_p,
                model,
                state,
                role,
            ),
            #[cfg(not(feature = "gguf-llama-cpu"))]
            InferenceEngine::Unavailable => Err(
                "llama.cpp CPU inference is not compiled in; enable the gguf-llama-cpu feature"
                    .into(),
            ),
        }
    }

    pub fn generate_with_chimera_controls_seeded(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        requested_context_tokens: usize,
        temperature: f32,
        top_p: f32,
        model: &KeimModel,
        state: &mut KeimState,
        role: usize,
        sampler_seed: u32,
    ) -> Result<InferenceOutput, String> {
        if messages.is_empty() {
            return Err("at least one chat message is required".to_string());
        }
        let engine = self
            .engine
            .lock()
            .map_err(|_| "GGUF runtime lock poisoned".to_string())?;
        match &*engine {
            #[cfg(feature = "gguf-llama-cpu")]
            InferenceEngine::Llama(runtime) => runtime.generate_with_chimera_controls_seeded(
                messages,
                max_tokens,
                requested_context_tokens,
                temperature,
                top_p,
                model,
                state,
                role,
                sampler_seed,
            ),
            #[cfg(not(feature = "gguf-llama-cpu"))]
            InferenceEngine::Unavailable => Err(
                "llama.cpp CPU inference is not compiled in; enable the gguf-llama-cpu feature"
                    .into(),
            ),
        }
    }
}

pub fn inspect_gguf(path: impl AsRef<Path>) -> Result<GgufFileInfo, String> {
    let path = path.as_ref();
    let metadata =
        std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("not a regular file: {}", path.display()));
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Err(format!("not a .gguf file: {}", path.display()));
    }
    let source_path = path
        .to_str()
        .ok_or_else(|| format!("GGUF path is not valid UTF-8: {}", path.display()))?;
    let source = crate::model_file::open_model(source_path)
        .map_err(|error| format!("invalid GGUF {}: {error}", path.display()))?;
    if source.format != "gguf" {
        return Err(format!("expected GGUF metadata, got {}", source.format));
    }
    let architecture = source
        .metadata
        .iter()
        .find_map(|(key, value)| (key == "general.architecture").then(|| value.clone()));
    let sampler_metadata = source
        .metadata
        .iter()
        .filter(|(key, _)| sampler_setting_name(key).is_some())
        .cloned()
        .collect();
    let family = architecture
        .as_deref()
        .map(family_for_architecture)
        .unwrap_or("Unknown architecture")
        .to_string();
    let runtime_status = architecture
        .as_deref()
        .map(runtime_status_for_architecture)
        .unwrap_or("No architecture metadata; not runnable in this catalog.")
        .to_string();
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model.gguf")
        .to_string();
    Ok(GgufFileInfo {
        path: path.canonicalize().unwrap_or_else(|_| path.to_path_buf()),
        source: source_for_path(path),
        quantization: infer_quantization(&file_name),
        file_name,
        size_bytes: metadata.len(),
        architecture,
        family,
        runtime_status,
        artifact_verification: ARTIFACT_METADATA_ONLY_STATUS.to_string(),
        chimera_status: CHIMERA_BRIDGE_AVAILABLE_STATUS.to_string(),
        sampler_metadata,
    })
}

fn source_for_path(path: &Path) -> String {
    for component in path
        .components()
        .filter_map(|component| component.as_os_str().to_str())
    {
        if let Some(repository) = component.strip_prefix("models--") {
            let mut parts = repository.splitn(2, "--");
            if let (Some(owner), Some(name)) = (parts.next(), parts.next()) {
                return format!("Hugging Face cache: {owner}/{name}");
            }
        }
    }
    "Local file; upstream source unknown".to_string()
}

fn infer_quantization(file_name: &str) -> Option<String> {
    const QUANTIZATIONS: &[&str] = &[
        "UD-Q4_K_XL",
        "UD-Q3_K_XL",
        "UD-IQ2_XXS",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ3_XS",
        "IQ4_XS",
        "Q2_K_S",
        "Q2_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_K_S",
        "Q4_K_M",
        "Q4_K_L",
        "Q5_K_S",
        "Q5_K_M",
        "Q5_K_L",
        "Q6_K",
        "Q8_0",
        "BF16",
        "F16",
        "F32",
    ];
    let upper = file_name.to_ascii_uppercase();
    QUANTIZATIONS
        .iter()
        .find(|quantization| upper.contains(**quantization))
        .map(|quantization| (*quantization).to_string())
}

/// Scan one existing directory, without following symlinks or copying files.
pub fn scan_gguf_directory(root: impl AsRef<Path>) -> Result<Vec<GgufFileInfo>, String> {
    let root = root
        .as_ref()
        .canonicalize()
        .map_err(|e| format!("could not open model directory: {e}"))?;
    if !root.is_dir() {
        return Err(format!(
            "model scan path is not a directory: {}",
            root.display()
        ));
    }
    let mut pending = vec![(root.clone(), 0usize)];
    let mut files = Vec::new();
    let mut examined = 0usize;
    while let Some((dir, depth)) = pending.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("could not read {}: {e}", dir.display()))?;
        for entry in entries {
            examined += 1;
            if examined > 50_000 {
                return Err("model scan stopped at the 50,000-entry safety limit".into());
            }
            let entry = entry.map_err(|e| format!("directory entry error: {e}"))?;
            let kind = entry
                .file_type()
                .map_err(|e| format!("could not inspect {}: {e}", entry.path().display()))?;
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() && depth < 4 {
                pending.push((entry.path(), depth + 1));
                continue;
            }
            if kind.is_file()
                && entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            {
                if let Ok(info) = inspect_gguf(entry.path()) {
                    files.push(info);
                    if files.len() >= 500 {
                        return Err("model scan stopped at the 500-GGUF safety limit".into());
                    }
                }
            }
        }
    }
    files.sort_by(|a, b| {
        a.file_name
            .to_ascii_lowercase()
            .cmp(&b.file_name.to_ascii_lowercase())
    });
    Ok(files)
}

pub fn family_for_architecture(architecture: &str) -> &'static str {
    match architecture.to_ascii_lowercase().as_str() {
        "gemma4" | "gemma-4" | "gemma4-assistant" | "gemma-4-assistant" => "Gemma 4",
        "qwen35" | "qwen3_5" | "qwen3.5" => "Qwen 3.5",
        "qwen3" => "Qwen 3",
        _ => "Other / unsupported",
    }
}

pub fn is_supported_architecture(architecture: &str) -> bool {
    matches!(
        architecture.to_ascii_lowercase().as_str(),
        "gemma4"
            | "gemma-4"
            | "gemma4-assistant"
            | "gemma-4-assistant"
            | "qwen35"
            | "qwen3_5"
            | "qwen3.5"
            | "qwen3"
    )
}

fn runtime_status_for_architecture(architecture: &str) -> &'static str {
    match architecture.to_ascii_lowercase().as_str() {
        "gemma4" | "gemma-4" | "gemma4-assistant" | "gemma-4-assistant" => {
            "llama.cpp Gemma 4 GGUF path; a selected file is confirmed when it loads. Optional CUDA uses all-layer offload when built and available."
        }
        "qwen35" | "qwen3_5" | "qwen3.5" => {
            "llama.cpp Qwen 3.5 GGUF path; 0.8B is the family smoke target. The 9B catalog entry has not been inference-tested here."
        }
        "qwen3" => {
            "llama.cpp Qwen 3 GGUF path (Tier 2/3 escalation); confirmed when a selected file loads and generates."
        }
        _ => "Unsupported by the current Gemma 4 / Qwen 3 / Qwen 3.5 runtime selection.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gguf-llama-cpu")]
    fn text_target(id: usize) -> ChimeraTokenTarget {
        ChimeraTokenTarget::UniversalInput {
            token: UniversalInputToken::TextBytes(vec![id as u8]),
            keim_text_ids: vec![id],
        }
    }

    #[cfg(feature = "gguf-llama-cpu")]
    fn test_resources(token_map: Vec<ChimeraTokenTarget>) -> ChimeraBridgeResources {
        let vocab_size = token_map.len();
        ChimeraBridgeResources {
            token_map,
            model_token_inputs: vec![None; vocab_size],
            model_token_outputs: vec![None; vocab_size],
            vocab_matches: 0,
            mapped_pieces: vocab_size,
            unused_tokens: 0,
            typed_special_tokens: 0,
            projected_text_tokens: 0,
            tuning_input_cosine: 0.0,
            tuning_output_cosine: 0.0,
            alignment_tuning_samples: 0,
            diagnostics: String::new(),
        }
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn gguf_common_input_matches_seeded_bytes_and_preserves_typed_events() {
        use crate::keimkern::{KeimConfig, KeimModel, ROLE_CHAT};
        use crate::tokenizer::BpeTokenizer;

        let tokenizer = BpeTokenizer::train("abcdefgh", 9, usize::MAX).unwrap();
        let mut config = KeimConfig::default();
        config.vocab = tokenizer.vocabulary().len();
        config.hidden = 16;
        config.layers = 1;
        config.basis_k = 1;
        config.rank = 2;
        config.emb_dim = 4;
        config.conv_width = 2;
        config.loops = 1;
        config.heads = 2;
        config.random_loops = false;
        let mut model = KeimModel::new(config);
        model.tokenizer = Some(tokenizer);
        model.enable_common_input_v1(2, 0.03).unwrap();

        let text = UniversalInputToken::TextBytes(b"common bytes".to_vec());
        let mut seeded_state = model.new_state(ROLE_CHAT);
        let seeded = model
            .step_common_input_with_hidden(&mut seeded_state, &text)
            .unwrap();

        let pieces = [b"common ".as_slice(), b"bytes".as_slice()];
        let mut gguf_state = model.new_state(ROLE_CHAT);
        let mut gguf = (Vec::new(), Vec::new());
        for piece in pieces {
            let target = ChimeraTokenTarget::UniversalInput {
                token: UniversalInputToken::TextBytes(piece.to_vec()),
                keim_text_ids: Vec::new(),
            };
            gguf = step_common_gguf_target(&model, &mut gguf_state, &target).unwrap();
        }
        assert_eq!(seeded, gguf);

        let mut control_state = model.new_state(ROLE_CHAT);
        let control = step_common_gguf_target(
            &model,
            &mut control_state,
            &ChimeraTokenTarget::UniversalInput {
                token: UniversalInputToken::ModelSpecial(ModelSpecialToken {
                    model_fingerprint: 42,
                    token_id: 3,
                    kind: ModelSpecialKind::Control,
                }),
                keim_text_ids: Vec::new(),
            },
        )
        .unwrap();
        let mut eog_state = model.new_state(ROLE_CHAT);
        let eog = step_common_gguf_target(
            &model,
            &mut eog_state,
            &ChimeraTokenTarget::UniversalInput {
                token: UniversalInputToken::ModelSpecial(ModelSpecialToken {
                    model_fingerprint: 42,
                    token_id: 3,
                    kind: ModelSpecialKind::EndOfGeneration,
                }),
                keim_text_ids: Vec::new(),
            },
        )
        .unwrap();
        assert!(control
            .0
            .iter()
            .zip(&eog.0)
            .any(|(a, b)| (a - b).abs() > 1e-8));

        let mut opaque_state = model.new_state(ROLE_CHAT);
        let opaque = step_common_gguf_target(
            &model,
            &mut opaque_state,
            &ChimeraTokenTarget::UniversalInput {
                token: UniversalInputToken::ModelToken(ModelTokenIdentity {
                    model_fingerprint: 42,
                    token_id: 8,
                    raw_bytes: vec![0xff, 0x00],
                }),
                keim_text_ids: Vec::new(),
            },
        )
        .unwrap();
        assert!(!opaque.0.is_empty());
        assert!(opaque.0.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn sampler_settings_prefer_metadata_then_config_then_safe_defaults() {
        let metadata = vec![
            ("sampling.temperature".to_string(), "0.6".to_string()),
            ("sampling.top_p".to_string(), "0.82".to_string()),
            (
                "sampling.repetition_penalty".to_string(),
                "1.18".to_string(),
            ),
            ("sampling.repeat_last_n".to_string(), "48".to_string()),
            ("sampling.top_k".to_string(), "-2".to_string()),
        ];
        let config = serde_json::json!({
            "temperature": 0.3,
            "top_p": 0.95,
            "top_k": 32,
            "min_p": 0.05,
            "typical_p": 0.9,
            "repetition_penalty": 1.3,
            "repeat_last_n": 96
        });
        let settings = resolve_sampler_settings(&metadata, Some(&config));

        assert_eq!(settings.temperature, 0.6);
        assert_eq!(settings.top_p, 0.82);
        assert_eq!(settings.repeat_penalty, 1.18);
        assert_eq!(settings.repeat_last_n, 48);
        assert_eq!(settings.top_k, Some(32));
        assert_eq!(settings.min_p, Some(0.05));
        assert_eq!(settings.typical_p, Some(0.9));
        assert!(settings.source.contains("GGUF metadata"));
        assert!(settings.source.contains("generation_config.json"));
        assert!(settings.source.contains("conservative defaults"));
    }

    #[test]
    fn sampler_settings_fall_back_conservatively_and_honor_do_sample_false() {
        let config = serde_json::json!({
            "do_sample": false,
            "top_p": 2.0,
            "top_k": -10,
            "repetition_penalty": 3.0
        });
        let settings = resolve_sampler_settings(&[], Some(&config));

        assert_eq!(settings.temperature, 0.0);
        assert_eq!(settings.top_p, 0.9);
        assert_eq!(settings.top_k, None);
        assert_eq!(settings.repeat_penalty, 1.1);
        assert_eq!(settings.repeat_last_n, 64);
        assert_eq!(settings.min_p, None);
        assert_eq!(settings.typical_p, None);
        assert!(settings.source.contains("generation_config.json"));
        assert!(settings.source.contains("conservative defaults"));
    }

    #[test]
    fn architecture_labels_do_not_claim_chimera_compatibility() {
        assert!(is_supported_architecture("gemma4"));
        assert!(is_supported_architecture("qwen3.5"));
        assert!(!is_supported_architecture("qwen2"));
        assert_eq!(family_for_architecture("qwen35"), "Qwen 3.5");
        assert!(INFERENCE_ONLY_CHIMERA_STATUS.contains("no Chimera bridge"));
        assert!(CHIMERA_BRIDGE_AVAILABLE_STATUS.contains("unverified"));
        assert!(CHIMERA_BRIDGE_AVAILABLE_STATUS.contains("bridge-only held-out"));
        assert!(CHIMERA_LOGIT_BRIDGE_STATUS.contains("structurally"));
        assert!(CHIMERA_LOGIT_BRIDGE_STATUS.contains("native GGUF graph remains active"));
        assert!(CHIMERA_SEMANTIC_ALIGNMENT_BLOCKED_STATUS.contains("BLOCKED"));
        assert!(CHIMERA_SEMANTIC_ALIGNMENT_BLOCKED_STATUS.contains("bridge-only held-out"));
        assert!(CHIMERA_SEMANTIC_ALIGNMENT_BLOCKED_STATUS
            .contains("does not test prompts or generation"));
        assert_eq!(
            CHIMERA_ALIGNMENT_EVALUATION_MODE,
            "offline-bridge-only-heldout-token-identity-projection"
        );
    }

    #[test]
    fn alignment_anchor_selection_is_deterministic_and_bounded() {
        let vocab_size = 8_192;
        let stride = (vocab_size / MAX_ALIGNMENT_ANCHORS).max(1);
        let select = || {
            let mut selected = Vec::new();
            for llama_id in 0..vocab_size {
                if should_select_alignment_anchor(selected.len(), llama_id, stride) {
                    selected.push(llama_id);
                }
            }
            selected
        };
        let first = select();
        assert_eq!(first, select());
        assert_eq!(first.len(), MAX_ALIGNMENT_ANCHORS);
        assert_eq!(
            &first[..MIN_INITIAL_ALIGNMENT_ANCHORS],
            &(0..MIN_INITIAL_ALIGNMENT_ANCHORS).collect::<Vec<_>>()
        );
        assert!(first[MIN_INITIAL_ALIGNMENT_ANCHORS..]
            .iter()
            .all(|llama_id| llama_id % stride == 0));
    }

    #[test]
    fn artifact_source_and_quantization_are_reported_separately() {
        let cache_path = Path::new(
            "/home/ubuntu/.cache/huggingface/hub/models--unsloth--Qwen3.5-9B-GGUF/snapshots/abc/Qwen3.5-9B-UD-Q4_K_XL.gguf",
        );
        assert_eq!(
            source_for_path(cache_path),
            "Hugging Face cache: unsloth/Qwen3.5-9B-GGUF"
        );
        assert_eq!(
            infer_quantization("Qwen3.5-9B-UD-Q4_K_XL.gguf").as_deref(),
            Some("UD-Q4_K_XL")
        );
        assert_eq!(infer_quantization("mystery.gguf"), None);
        assert_eq!(
            source_for_path(Path::new("/models/unknown.gguf")),
            "Local file; upstream source unknown"
        );
    }

    #[test]
    fn gguf_inspection_retains_numeric_sampler_metadata() {
        fn push_string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        push_string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        push_string(&mut bytes, "gemma4");
        for (key, value) in [
            ("sampling.temperature", 0.65f32),
            ("sampling.top_p", 0.84f32),
            ("sampling.repetition_penalty", 1.12f32),
        ] {
            push_string(&mut bytes, key);
            bytes.extend_from_slice(&6u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let path = crate::test_support::unique_temp_path("gguf-sampler-metadata.gguf");
        std::fs::write(&path, bytes).unwrap();
        let info = inspect_gguf(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(info.architecture.as_deref(), Some("gemma4"));
        assert_eq!(
            metadata_sampler_value(&info.sampler_metadata, "temperature"),
            Some(0.65)
        );
        assert_eq!(
            metadata_sampler_value(&info.sampler_metadata, "top_p"),
            Some(0.84)
        );
        assert_eq!(
            metadata_sampler_value(&info.sampler_metadata, "repeat_penalty"),
            Some(1.12)
        );
    }

    #[test]
    fn automatic_settings_respect_model_size_and_device_caps() {
        const GIB: u64 = 1_073_741_824;
        assert_eq!(auto_context_size(8_192, GIB, false), 4_096);
        assert_eq!(auto_context_size(8_192, 3 * GIB, false), 2_048);
        assert_eq!(auto_context_size(8_192, 5 * GIB, false), 1_024);
        assert_eq!(auto_context_size(8_192, 5 * GIB, true), 2_048);
        assert_eq!(auto_context_size(8_192, 9 * GIB, true), 1_024);
        assert_eq!(auto_context_size(64, GIB, false), 256);

        let (cpu_decode, cpu_batch) = auto_thread_counts(false);
        let (gpu_decode, gpu_batch) = auto_thread_counts(true);
        assert!(cpu_decode > 0 && cpu_batch > 0);
        assert!(gpu_decode > 0 && gpu_decode <= 4 && gpu_batch > 0 && gpu_batch <= 8);
    }

    #[test]
    fn rolling_context_bounds_overlap_and_finish_reasons_are_explicit() {
        assert_eq!(effective_context_size(128, 4_096), 256);
        assert_eq!(effective_context_size(512, 4_096), 512);
        assert_eq!(effective_context_size(8_192, 2_048), 2_048);
        assert_eq!(effective_context_size(32_768, 64), 256);

        assert_eq!(rolling_overlap_tokens(256), 64);
        assert_eq!(rolling_overlap_tokens(512), 128);
        assert_eq!(rolling_overlap_tokens(4_096), 128);
        assert!(rolling_overlap_tokens(256) < 256);

        assert_eq!(gguf_finish_reason(true), "stop");
        assert_eq!(gguf_finish_reason(false), "length");
    }

    #[test]
    fn curated_catalog_excludes_large_qwen_variants() {
        assert!(CURATED_MODELS.iter().any(|model| model.parameters == "9B"));
        assert!(CURATED_MODELS
            .iter()
            .all(|model| !model.parameters.contains("20B")));
        let gemma_e4b = CURATED_MODELS
            .iter()
            .find(|model| model.parameters == "E4B")
            .unwrap();
        assert!(gemma_e4b
            .repository_url
            .contains("unsloth/gemma-4-E4B-it-GGUF"));
        assert!(gemma_e4b.recommended_quant.contains("4.98 GB"));
        assert!(CURATED_MODELS
            .iter()
            .any(|model| model.parameters == "2B" && model.recommended_quant.contains("1.28 GB")));
        assert!(CURATED_MODELS
            .iter()
            .any(|model| model.parameters == "0.8B" && model.recommended_quant.contains("533 MB")));
        assert!(CURATED_MODELS
            .iter()
            .all(|model| model.chimera_status.contains("unverified")));
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn chimera_logits_change_gguf_candidates_before_selection() {
        use llama_cpp_2::token::data::LlamaTokenData;
        use llama_cpp_2::token::data_array::LlamaTokenDataArray;
        use llama_cpp_2::token::LlamaToken;

        let mut candidates = LlamaTokenDataArray::new(
            vec![
                LlamaTokenData::new(LlamaToken(0), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(1), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(2), 0.0, 0.0),
            ],
            false,
        );
        let resources = test_resources(vec![text_target(0), text_target(1), text_target(0)]);
        let chimera_logits = [-2.0, 2.0];
        let adjusted = apply_chimera_logit_bias(
            &mut candidates,
            &chimera_logits,
            &[],
            &resources,
            CHIMERA_LOGIT_STRENGTH,
        );

        assert_eq!(adjusted, 3);
        assert!(candidates.data[1].logit() > candidates.data[0].logit());
        assert_eq!(candidates.sample_token_greedy(), LlamaToken(1));
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn unmapped_candidate_fails_closed() {
        use llama_cpp_2::token::data::LlamaTokenData;
        use llama_cpp_2::token::data_array::LlamaTokenDataArray;
        use llama_cpp_2::token::LlamaToken;

        let mut candidates = LlamaTokenDataArray::new(
            vec![
                LlamaTokenData::new(LlamaToken(0), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(1), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(2), 0.0, 0.0),
            ],
            false,
        );
        let resources = test_resources(vec![text_target(0), text_target(1)]);
        let before = candidates
            .data
            .iter()
            .map(|item| item.logit())
            .collect::<Vec<_>>();
        let changed = apply_chimera_logit_bias(
            &mut candidates,
            &[-1.0, 1.0],
            &[],
            &resources,
            CHIMERA_LOGIT_STRENGTH,
        );

        assert_eq!(changed, 0);
        assert_eq!(
            candidates
                .data
                .iter()
                .map(|item| item.logit())
                .collect::<Vec<_>>(),
            before
        );
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn unused_candidate_is_masked_and_active_candidates_are_fused() {
        use llama_cpp_2::token::data::LlamaTokenData;
        use llama_cpp_2::token::data_array::LlamaTokenDataArray;
        use llama_cpp_2::token::LlamaToken;

        let mut candidates = LlamaTokenDataArray::new(
            vec![
                LlamaTokenData::new(LlamaToken(0), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(1), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(2), 100.0, 0.0),
            ],
            false,
        );
        let resources = test_resources(vec![
            text_target(0),
            text_target(1),
            ChimeraTokenTarget::Unused,
        ]);
        let changed = apply_chimera_logit_bias(
            &mut candidates,
            &[-1.0, 1.0],
            &[],
            &resources,
            CHIMERA_LOGIT_STRENGTH,
        );

        assert_eq!(changed, 2);
        assert_eq!(candidates.data[2].logit(), f32::NEG_INFINITY);
        assert!(candidates.data[1].logit() > candidates.data[0].logit());
        assert_eq!(candidates.sample_token_greedy(), LlamaToken(1));
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn typed_model_special_candidate_uses_its_projected_readout_row() {
        use llama_cpp_2::token::data::LlamaTokenData;
        use llama_cpp_2::token::data_array::LlamaTokenDataArray;
        use llama_cpp_2::token::LlamaToken;

        let special = ChimeraTokenTarget::UniversalInput {
            token: UniversalInputToken::ModelSpecial(ModelSpecialToken {
                model_fingerprint: 77,
                token_id: 1,
                kind: ModelSpecialKind::EndOfGeneration,
            }),
            keim_text_ids: Vec::new(),
        };
        let mut resources = test_resources(vec![text_target(0), special, text_target(1)]);
        resources.model_token_outputs[1] = Some(vec![1.0, 0.0]);
        resources.typed_special_tokens = 1;
        let mut candidates = LlamaTokenDataArray::new(
            vec![
                LlamaTokenData::new(LlamaToken(0), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(1), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(2), 0.0, 0.0),
            ],
            false,
        );

        let changed = apply_chimera_logit_bias(
            &mut candidates,
            &[0.0, 1.0],
            &[4.0, 0.0],
            &resources,
            CHIMERA_LOGIT_STRENGTH,
        );

        assert_eq!(changed, 3);
        assert!(candidates.data[1].logit() > candidates.data[0].logit());
        assert!(candidates.data[1].logit() > candidates.data[2].logit());
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn opaque_model_token_retains_raw_bytes_and_uses_its_projected_readout() {
        use llama_cpp_2::token::data::LlamaTokenData;
        use llama_cpp_2::token::data_array::LlamaTokenDataArray;
        use llama_cpp_2::token::LlamaToken;

        let raw_bytes = vec![0x23, 0xff, 0x00];
        let fallback = ChimeraTokenTarget::UniversalInput {
            token: UniversalInputToken::ModelToken(ModelTokenIdentity {
                model_fingerprint: 91,
                token_id: 1,
                raw_bytes: raw_bytes.clone(),
            }),
            keim_text_ids: Vec::new(),
        };
        let ChimeraTokenTarget::UniversalInput {
            token: UniversalInputToken::ModelToken(identity),
            keim_text_ids,
        } = &fallback
        else {
            panic!("fallback must retain a model-token identity");
        };
        assert_eq!(identity.raw_bytes, raw_bytes);
        assert!(keim_text_ids.is_empty());

        let mut resources = test_resources(vec![text_target(0), fallback, text_target(1)]);
        resources.model_token_outputs[1] = Some(vec![1.0, 0.0]);
        resources.projected_text_tokens = 1;
        let mut candidates = LlamaTokenDataArray::new(
            vec![
                LlamaTokenData::new(LlamaToken(0), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(1), 0.0, 0.0),
                LlamaTokenData::new(LlamaToken(2), 0.0, 0.0),
            ],
            false,
        );

        let changed = apply_chimera_logit_bias(
            &mut candidates,
            &[0.0, 1.0],
            &[4.0, 0.0],
            &resources,
            CHIMERA_LOGIT_STRENGTH,
        );
        assert_eq!(changed, 3);
        assert!(candidates.data[1].logit() > candidates.data[0].logit());
        assert!(candidates.data[1].logit() > candidates.data[2].logit());
    }

    #[cfg(feature = "gguf-llama-cpu")]
    #[test]
    fn earlier_token_changes_later_chimera_logits_and_candidate_bias() {
        use crate::keimkern::{KeimConfig, KeimModel, ROLE_CHAT};
        use crate::tokenizer::BpeTokenizer;
        use llama_cpp_2::token::data::LlamaTokenData;
        use llama_cpp_2::token::data_array::LlamaTokenDataArray;
        use llama_cpp_2::token::LlamaToken;

        let tokenizer = BpeTokenizer::train("abcdefgh", 9, usize::MAX).unwrap();
        let mut config = KeimConfig::default();
        config.vocab = tokenizer.vocabulary().len();
        config.hidden = 16;
        config.layers = 1;
        config.basis_k = 1;
        config.rank = 2;
        config.emb_dim = 4;
        config.conv_width = 2;
        config.loops = 1;
        config.heads = 2;
        config.random_loops = false;
        let mut model = KeimModel::new(config);
        model.tokenizer = Some(tokenizer);

        let mut left_state = model.new_state(ROLE_CHAT);
        let mut right_state = model.new_state(ROLE_CHAT);
        model.step(&mut left_state, 1);
        model.step(&mut right_state, 2);
        for token in [3, 4] {
            model.step(&mut left_state, token);
            model.step(&mut right_state, token);
        }
        let left_logits = model.step(&mut left_state, 5);
        let right_logits = model.step(&mut right_state, 5);
        let max_logit_delta = left_logits
            .iter()
            .zip(&right_logits)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_logit_delta > 1e-7, "delta={max_logit_delta}");

        let resources = test_resources((0..6).map(text_target).collect());
        let make_candidates = || {
            LlamaTokenDataArray::new(
                (1..6)
                    .map(|id| LlamaTokenData::new(LlamaToken(id), 0.0, 0.0))
                    .collect(),
                false,
            )
        };
        let mut left_candidates = make_candidates();
        let mut right_candidates = make_candidates();
        assert!(
            apply_chimera_logit_bias(
                &mut left_candidates,
                &left_logits,
                &[],
                &resources,
                CHIMERA_LOGIT_STRENGTH,
            ) > 0
        );
        assert!(
            apply_chimera_logit_bias(
                &mut right_candidates,
                &right_logits,
                &[],
                &resources,
                CHIMERA_LOGIT_STRENGTH,
            ) > 0
        );
        let left_bias = left_candidates
            .data
            .iter()
            .map(|item| item.logit())
            .collect::<Vec<_>>();
        let right_bias = right_candidates
            .data
            .iter()
            .map(|item| item.logit())
            .collect::<Vec<_>>();
        assert_ne!(left_bias, right_bias);
    }
}
