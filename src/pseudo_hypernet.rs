//! Task-conditioned procedural Hypernetwork for the Pseudo-AI specialist tier.
//!
//! This is deliberately separate from the Seed/Chimera core-side alpha
//! hypernetwork. It encodes a bounded prompt/intent signature with deterministic
//! bipolar HDC vectors and generates temporary mixture coefficients over the
//! existing symbolic, ML/data, and media specialists. The code-defined cue
//! prototypes are not learned parameters; this module makes no quality claim.
//! Coefficients are recomputed per call and are never persisted.

const DIM: usize = 128;
const MAX_TOKENS: usize = 96;
const CONFIDENCE_TIE_MARGIN: f32 = 0.05;
const SPECIALIST_CUES: &[&str] = &[
    "math",
    "calculate",
    "equation",
    "logic",
    "graph",
    "path",
    "date",
    "calendar",
    "code",
    "rust",
    "python",
    "compile",
    "syntax",
    "sql",
    "regex",
    "chemistry",
    "constraint",
    "solver",
    "symbolic",
    "intent_math",
    "intent_units",
    "intent_dates",
    "intent_shortest-path",
    "intent_program-synthesis",
    "machine",
    "learning",
    "model",
    "dataset",
    "classify",
    "classification",
    "cluster",
    "kmeans",
    "pca",
    "predict",
    "prediction",
    "forecast",
    "anomaly",
    "regression",
    "statistics",
    "data",
    "intent_classify",
    "intent_kmeans",
    "intent_pca",
    "intent_forecast",
    "intent_anomalies",
    "image",
    "picture",
    "photo",
    "visual",
    "video",
    "frame",
    "audio",
    "sound",
    "music",
    "ocr",
    "layout",
    "speech",
    "intent_music",
    "intent_template-match",
    "intent_fingerprint",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Specialist {
    Symbolic,
    MlData,
    Media,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertMix {
    pub symbolic: f32,
    pub ml_data: f32,
    pub media: f32,
}

impl ExpertMix {
    pub fn weight(self, specialist: Specialist) -> f32 {
        match specialist {
            Specialist::Symbolic => self.symbolic,
            Specialist::MlData => self.ml_data,
            Specialist::Media => self.media,
        }
    }

    /// Select a candidate using specialist weights only when confidence values
    /// are close. Larger confidence differences remain decisive.
    pub fn compare_candidates(
        self,
        left: (Specialist, f32),
        right: (Specialist, f32),
    ) -> std::cmp::Ordering {
        let confidence_delta = left.1 - right.1;
        if confidence_delta.abs() <= CONFIDENCE_TIE_MARGIN {
            self.weight(left.0).total_cmp(&self.weight(right.0))
        } else {
            left.1.total_cmp(&right.1)
        }
    }
}

/// Generate normalized temporary mixture coefficients from a task signature.
/// `intent` is an optional typed label supplied by the existing natural-intent
/// router. This is deterministic inference with fixed code-defined prototypes,
/// not a trained neural hypernetwork.
pub fn generate_expert_mix(query: &str, intent: Option<&str>) -> ExpertMix {
    let mut query_tokens = tokenize(query);
    if let Some(intent) = intent {
        if !intent.trim().is_empty() {
            query_tokens.push(format!("intent_{}", intent.to_ascii_lowercase()));
        }
    }
    query_tokens.truncate(MAX_TOKENS);

    let query_hv = bundle_tokens(query_tokens.iter().map(String::as_str));
    let query_set = query_tokens
        .iter()
        .map(String::as_str)
        .collect::<std::collections::HashSet<_>>();

    // Hash similarities are arbitrary for unrelated tokens. Do not let those
    // activations introduce a preference when no known cue is present.
    if !SPECIALIST_CUES.iter().any(|cue| query_set.contains(cue)) {
        return ExpertMix {
            symbolic: 1.0 / 3.0,
            ml_data: 1.0 / 3.0,
            media: 1.0 / 3.0,
        };
    }

    let symbolic = prototype_similarity(
        &query_hv,
        &query_set,
        &[
            "math",
            "calculate",
            "equation",
            "logic",
            "graph",
            "path",
            "date",
            "calendar",
            "code",
            "rust",
            "python",
            "compile",
            "syntax",
            "sql",
            "regex",
            "chemistry",
            "constraint",
            "solver",
            "symbolic",
            "intent_math",
            "intent_units",
            "intent_dates",
            "intent_shortest-path",
            "intent_program-synthesis",
        ],
    );
    let ml_data = prototype_similarity(
        &query_hv,
        &query_set,
        &[
            "machine",
            "learning",
            "model",
            "dataset",
            "classify",
            "classification",
            "cluster",
            "kmeans",
            "pca",
            "predict",
            "prediction",
            "forecast",
            "anomaly",
            "regression",
            "statistics",
            "data",
            "intent_classify",
            "intent_kmeans",
            "intent_pca",
            "intent_forecast",
            "intent_anomalies",
        ],
    );
    let media = prototype_similarity(
        &query_hv,
        &query_set,
        &[
            "image",
            "picture",
            "photo",
            "visual",
            "video",
            "frame",
            "audio",
            "sound",
            "music",
            "ocr",
            "layout",
            "speech",
            "intent_music",
            "intent_template-match",
            "intent_fingerprint",
        ],
    );

    // A small softmax turns prototype activations into bounded coefficients.
    // Temperature is fixed and intentionally conservative pending paired tests.
    let logits = [symbolic * 4.0, ml_data * 4.0, media * 4.0];
    let peak = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let exps = logits.map(|value| (value - peak).exp());
    let total = exps.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    ExpertMix {
        symbolic: exps[0] / total,
        ml_data: exps[1] / total,
        media: exps[2] / total,
    }
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .filter(|token| token.len() > 1)
        .take(MAX_TOKENS)
        .map(str::to_string)
        .collect()
}

fn stable_hash(text: &str) -> u64 {
    text.as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn token_hv(token: &str) -> [f32; DIM] {
    let seed = stable_hash(token);
    std::array::from_fn(|lane| {
        if splitmix64(seed ^ lane as u64) & 1 == 0 {
            -1.0
        } else {
            1.0
        }
    })
}

fn bundle_tokens<'a>(tokens: impl Iterator<Item = &'a str>) -> [f32; DIM] {
    let mut vector = [0.0_f32; DIM];
    for token in tokens {
        let encoded = token_hv(token);
        for (slot, value) in vector.iter_mut().zip(encoded) {
            *slot += value;
        }
    }
    vector
}

fn prototype_similarity(
    query: &[f32; DIM],
    query_tokens: &std::collections::HashSet<&str>,
    prototype_tokens: &[&str],
) -> f32 {
    let prototype = bundle_tokens(prototype_tokens.iter().copied());
    let dot = query
        .iter()
        .zip(prototype.iter())
        .map(|(a, b)| a * b)
        .sum::<f32>();
    let query_norm = query.iter().map(|v| v * v).sum::<f32>().sqrt();
    let prototype_norm = prototype.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cosine = if query_norm == 0.0 || prototype_norm == 0.0 {
        0.0
    } else {
        dot / (query_norm * prototype_norm)
    };
    let direct_cues = prototype_tokens
        .iter()
        .filter(|token| !token.starts_with("intent_") && query_tokens.contains(**token))
        .count() as f32;
    // Exact cue overlap stabilizes the HDC similarity for very short prompts.
    (cosine + (direct_cues * 0.12)).clamp(-1.0, 1.5)
}

pub fn resident_bytes() -> usize {
    // Fixed prototypes and code tables; task vectors and coefficients are transient.
    4096
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(mix: ExpertMix) -> f32 {
        mix.symbolic + mix.ml_data + mix.media
    }

    #[test]
    fn generated_mix_is_deterministic_normalized_and_bounded() {
        let query = "classify this dataset and predict anomalies";
        let first = generate_expert_mix(query, Some("classify"));
        let second = generate_expert_mix(query, Some("classify"));
        assert_eq!(first, second);
        assert!((sum(first) - 1.0).abs() < 1e-6);
        for weight in [first.symbolic, first.ml_data, first.media] {
            assert!(weight.is_finite() && (0.0..=1.0).contains(&weight));
        }
    }

    #[test]
    fn unrelated_prompt_gets_neutral_mix() {
        let mix = generate_expert_mix("please tell me about the weather tomorrow", None);
        assert_eq!(mix.symbolic, 1.0 / 3.0);
        assert_eq!(mix.ml_data, 1.0 / 3.0);
        assert_eq!(mix.media, 1.0 / 3.0);
    }

    #[test]
    fn cue_and_supported_typed_intent_still_favor_their_family() {
        let cue = generate_expert_mix("show me this picture", None);
        let typed_intent = generate_expert_mix("unrelated words", Some("forecast"));
        assert!(cue.media > cue.symbolic && cue.media > cue.ml_data);
        assert!(
            typed_intent.ml_data > typed_intent.symbolic
                && typed_intent.ml_data > typed_intent.media
        );
    }

    #[test]
    fn clear_task_cues_prioritize_the_matching_specialist() {
        let code = generate_expert_mix("compile this Rust syntax error", Some("format-code"));
        let data = generate_expert_mix("cluster this dataset with kmeans", Some("kmeans"));
        let media = generate_expert_mix("describe this video frame and audio", Some("music"));
        assert!(code.symbolic > code.ml_data && code.symbolic > code.media);
        assert!(data.ml_data > data.symbolic && data.ml_data > data.media);
        assert!(media.media > media.symbolic && media.media > media.ml_data);
    }

    #[test]
    fn confidence_dominates_unless_candidates_are_close() {
        let mix = generate_expert_mix("video frame", None);
        assert_eq!(
            mix.compare_candidates((Specialist::Media, 0.9), (Specialist::Symbolic, 0.7)),
            std::cmp::Ordering::Greater
        );
        assert_eq!(
            mix.compare_candidates((Specialist::Media, 0.88), (Specialist::Symbolic, 0.87)),
            std::cmp::Ordering::Greater
        );
    }
}
