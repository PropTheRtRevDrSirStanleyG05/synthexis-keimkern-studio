//! Universal tokenizer layer for Orion-Synthexis (spike).
//!
//! This module provides the byte-lossless common input representation used by
//! the persisted Chimera byte/event encoder, along with a separate experimental
//! universal byte-BPE tokenizer and adapter utilities. Native checkpoint BPE
//! remains the output vocabulary and legacy supervised-training format.
//!
//! Design:
//! - Base alphabet = 256 raw bytes. No `<unk>` ever: any text, code, or
//!   media bytes encode/decode losslessly, including invalid UTF-8.
//! - Learned byte-pair merges on top (true byte-BPE) recover most of the
//!   sequence-length efficiency of native BPE at a chosen vocab size.
//! - Expert mapping: expert token -> universal ids by encoding its byte
//!   string; universal bytes -> expert ids by DP segmentation (fewest expert
//!   tokens), with byte-fallback when the expert has byte tokens.
//! - Embedding stitching: expert embedding row initialized as mean of its
//!   universal token embeddings (anchor tokens shared verbatim across
//!   vocabs); adapter parameter/byte cost computed exactly.
//! - Token healing: backtrack a prompt suffix to a universal token boundary
//!   and constrain continuation to tokens extending the healed prefix.
//!
//! The full learned universal BPE vocabulary is not stored in Keim checkpoints.
//! KEIMKRN6/7/8 store a fixed trainable common byte/event input encoder; production
//! app/API text and GGUF text/control/EOG/opaque inputs step those rows directly
//! through Chimera. The dense output head remains native BPE. Online supervision
//! can use virtual UTF-8 byte targets. KEIMKRN7 exposes only trained byte IDs;
//! KEIMKRN8 scores every byte ID, with version-gated UTF-8-safe decoding.

use crate::keimkern::{KeimModel, KeimState};
use crate::tokenizer::BpeTokenizer;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub const SPECIAL_PAD: u32 = 0;
pub const SPECIAL_BOS: u32 = 1;
pub const SPECIAL_EOS: u32 = 2;
pub const SPECIAL_SEP: u32 = 3;
pub const BYTE_OFFSET: u32 = 4;
pub const BASE_VOCAB: usize = BYTE_OFFSET as usize + 256;

/// Byte-lossless universal tokenizer: 256 byte base + learned merges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniversalTokenizer {
    /// Token byte strings; index = token id. First BASE_VOCAB entries are
    /// specials (empty) + single bytes.
    tokens: Vec<Vec<u8>>,
    merges: Vec<(u32, u32)>,
    ranks: HashMap<(u32, u32), usize>,
    token_ids: HashMap<Vec<u8>, u32>,
}

impl UniversalTokenizer {
    pub fn byte_only() -> Self {
        let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); BYTE_OFFSET as usize];
        for b in 0..=255u8 {
            tokens.push(vec![b]);
        }
        Self::from_tokens(tokens, Vec::new())
    }

    fn from_tokens(tokens: Vec<Vec<u8>>, merges: Vec<(u32, u32)>) -> Self {
        let ranks = merges.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let token_ids = tokens
            .iter()
            .enumerate()
            .skip(BYTE_OFFSET as usize)
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        Self {
            tokens,
            merges,
            ranks,
            token_ids,
        }
    }

    /// Train byte-pair merges on raw corpus bytes up to `vocab_size`.
    /// Deterministic: frequency ties broken by pair ids.
    pub fn train(corpus: &[u8], vocab_size: usize, min_pair_frequency: usize) -> Self {
        let mut tok = Self::byte_only();
        if vocab_size <= BASE_VOCAB || corpus.len() < 2 {
            return tok;
        }
        let mut seq: Vec<u32> = corpus.iter().map(|&b| BYTE_OFFSET + b as u32).collect();
        while tok.tokens.len() < vocab_size {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for w in seq.windows(2) {
                *counts.entry((w[0], w[1])).or_default() += 1;
            }
            let best = counts
                .into_iter()
                .filter(|(_, c)| *c >= min_pair_frequency.max(1))
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(((l, r), _)) = best else { break };
            let new_id = tok.tokens.len() as u32;
            let mut merged = tok.tokens[l as usize].clone();
            merged.extend_from_slice(&tok.tokens[r as usize]);
            tok.tokens.push(merged);
            tok.merges.push((l, r));
            let mut out = Vec::with_capacity(seq.len());
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == l && seq[i + 1] == r {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(seq[i]);
                    i += 1;
                }
            }
            seq = out;
        }
        Self::from_tokens(tok.tokens, tok.merges)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map(|v| &v[..]).unwrap_or(&[])
    }

    pub fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        let mut seq: Vec<u32> = bytes.iter().map(|&b| BYTE_OFFSET + b as u32).collect();
        if self.merges.is_empty() {
            return seq;
        }
        loop {
            let mut best: Option<usize> = None;
            for w in seq.windows(2) {
                if let Some(&rank) = self.ranks.get(&(w[0], w[1])) {
                    if best.map_or(true, |b| rank < b) {
                        best = Some(rank);
                    }
                }
            }
            let Some(rank) = best else { break };
            let (l, r) = self.merges[rank];
            let new_id = (BASE_VOCAB + rank) as u32;
            let mut out = Vec::with_capacity(seq.len());
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == l && seq[i + 1] == r {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(seq[i]);
                    i += 1;
                }
            }
            seq = out;
        }
        seq
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id));
        }
        out
    }

    /// Serialized size estimate: token byte strings + merge pairs.
    pub fn serialized_bytes(&self) -> usize {
        self.tokens.iter().map(|t| t.len() + 2).sum::<usize>() + self.merges.len() * 8
    }

    /// Token healing: split `prompt` into (stable prefix ids, healed suffix
    /// bytes). The suffix is the longest tail that could be extended by a
    /// continuation into a longer universal token; generation should be
    /// constrained to tokens whose bytes start with the suffix.
    pub fn heal(&self, prompt: &[u8]) -> (Vec<u32>, Vec<u8>) {
        // Find longest suffix of prompt that is a proper prefix of some token.
        let max_suffix = self
            .tokens
            .iter()
            .map(|t| t.len())
            .max()
            .unwrap_or(1)
            .min(prompt.len());
        for suffix_len in (1..=max_suffix).rev() {
            let suffix = &prompt[prompt.len() - suffix_len..];
            let extendable = self
                .tokens
                .iter()
                .skip(BYTE_OFFSET as usize)
                .any(|t| t.len() > suffix_len && t.starts_with(suffix));
            if extendable {
                let prefix = &prompt[..prompt.len() - suffix_len];
                return (self.encode(prefix), suffix.to_vec());
            }
        }
        (self.encode(prompt), Vec::new())
    }

    /// Universal token ids whose byte string starts with `prefix`
    /// (continuation constraint after healing).
    pub fn continuations(&self, prefix: &[u8]) -> Vec<u32> {
        self.tokens
            .iter()
            .enumerate()
            .skip(BYTE_OFFSET as usize)
            .filter(|(_, t)| t.starts_with(prefix))
            .map(|(i, _)| i as u32)
            .collect()
    }
}

/// One expert model's vocabulary, as raw token byte strings.
#[derive(Debug, Clone)]
pub struct ExpertVocab {
    pub name: String,
    pub tokens: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
    max_token_len: usize,
    has_byte_fallback: bool,
}

impl ExpertVocab {
    pub fn new(name: &str, tokens: Vec<Vec<u8>>) -> Self {
        let ids: HashMap<Vec<u8>, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let max_token_len = tokens.iter().map(|t| t.len()).max().unwrap_or(0);
        let has_byte_fallback = (0..=255u8).all(|b| ids.contains_key(&vec![b][..]));
        Self {
            name: name.to_string(),
            tokens,
            ids,
            max_token_len,
            has_byte_fallback,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Expert token -> universal ids (encode its byte string).
    pub fn to_universal(&self, uni: &UniversalTokenizer, expert_id: u32) -> Vec<u32> {
        uni.encode(&self.tokens[expert_id as usize])
    }

    /// Bytes -> expert ids via DP segmentation minimizing token count.
    /// Returns (ids, unk_bytes). With byte fallback unk_bytes is always 0.
    pub fn encode_bytes(&self, bytes: &[u8]) -> (Vec<u32>, usize) {
        let n = bytes.len();
        // dp[i] = min tokens to encode bytes[i..]; choice[i] = token id/len.
        let mut dp = vec![usize::MAX; n + 1];
        let mut choice: Vec<Option<(u32, usize)>> = vec![None; n + 1];
        dp[n] = 0;
        for i in (0..n).rev() {
            let max_len = self.max_token_len.min(n - i);
            for len in 1..=max_len {
                if dp[i + len] == usize::MAX {
                    continue;
                }
                if let Some(&id) = self.ids.get(&bytes[i..i + len]) {
                    if dp[i + len] + 1 < dp[i] {
                        dp[i] = dp[i + len] + 1;
                        choice[i] = Some((id, len));
                    }
                }
            }
            if dp[i] == usize::MAX && !self.has_byte_fallback {
                // Skip one byte as unknown (cost 1 pseudo-token).
                dp[i] = dp[i + 1].saturating_add(1);
                choice[i] = None;
            }
        }
        let mut ids = Vec::new();
        let mut unk = 0usize;
        let mut i = 0;
        while i < n {
            match choice[i] {
                Some((id, len)) => {
                    ids.push(id);
                    i += len;
                }
                None => {
                    unk += 1;
                    i += 1;
                }
            }
        }
        (ids, unk)
    }

    /// Losslessly tokenize an expert byte stream in shared universal space.
    ///
    /// The expert vocabulary is used to verify that the source can represent
    /// the byte stream; the full reconstructed stream is then normalized at
    /// once, so the result is independent of expert token boundaries.
    pub fn encode_to_universal(
        &self,
        uni: &UniversalTokenizer,
        bytes: &[u8],
    ) -> Result<Vec<u32>, String> {
        let (expert_ids, unknown_bytes) = self.encode_bytes(bytes);
        if unknown_bytes != 0 {
            return Err(format!(
                "expert vocabulary cannot represent {unknown_bytes} byte(s) losslessly"
            ));
        }
        let mut reconstructed = Vec::with_capacity(bytes.len());
        for expert_id in expert_ids {
            let Some(token) = self.tokens.get(expert_id as usize) else {
                return Err(format!(
                    "expert token id {expert_id} is outside its vocabulary"
                ));
            };
            reconstructed.extend_from_slice(token);
        }
        if reconstructed != bytes {
            return Err("expert vocabulary mapping did not preserve the source byte stream".into());
        }
        Ok(uni.encode(&reconstructed))
    }

    /// Fraction of expert tokens whose byte string exists verbatim as a
    /// universal token (anchor tokens for embedding alignment).
    pub fn anchor_fraction(&self, uni: &UniversalTokenizer) -> f64 {
        if self.tokens.is_empty() {
            return 0.0;
        }
        let anchors = self
            .tokens
            .iter()
            .filter(|t| uni.token_ids.contains_key(*t))
            .count();
        anchors as f64 / self.tokens.len() as f64
    }

    /// Mean universal tokens per expert token (mapping expansion cost).
    pub fn mean_universal_len(&self, uni: &UniversalTokenizer) -> f64 {
        if self.tokens.is_empty() {
            return 0.0;
        }
        let total: usize = self.tokens.iter().map(|t| uni.encode(t).len()).sum();
        total as f64 / self.tokens.len() as f64
    }
}

/// Super-tokenizer: union of expert vocabs, deduped by byte string.
pub fn union_vocab(experts: &[ExpertVocab]) -> (usize, usize) {
    let mut seen: HashSet<&[u8]> = HashSet::new();
    let mut total = 0usize;
    for e in experts {
        total += e.tokens.len();
        for t in &e.tokens {
            seen.insert(t);
        }
    }
    (seen.len(), total)
}

/// Embedding-stitching adapter cost for one expert.
/// - Mean-pool init: no learned params, expert row = mean of universal rows
///   (requires shared dim or a projection).
/// - Learned projection: core_dim x expert_dim matrix (+ optional low-rank).
/// Returns (full_projection_bytes_f16, lowrank_bytes_f16, mean_pool_bytes).
pub fn stitching_cost(
    core_vocab: usize,
    core_dim: usize,
    expert_dim: usize,
    rank: usize,
) -> (usize, usize, usize) {
    let full = core_dim * expert_dim * 2;
    let lowrank = (core_dim * rank + rank * expert_dim) * 2;
    let _ = core_vocab;
    (full, lowrank, 0)
}

/// Initialize expert embedding rows by mean-pooling universal embeddings.
/// `uni_emb` is [uni_vocab][dim] row-major; returns [expert_vocab][dim].
pub fn mean_pool_embeddings(
    uni: &UniversalTokenizer,
    expert: &ExpertVocab,
    uni_emb: &[f32],
    dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; expert.tokens.len() * dim];
    for (row, token) in expert.tokens.iter().enumerate() {
        let ids = uni.encode(token);
        if ids.is_empty() {
            continue;
        }
        for id in &ids {
            let src = &uni_emb[*id as usize * dim..(*id as usize + 1) * dim];
            for d in 0..dim {
                out[row * dim + d] += src[d] / ids.len() as f32;
            }
        }
    }
    out
}

/// Metrics for a byte-composition embedding alignment into an existing Keim
/// input space. Special tokens and universal pieces that are not valid UTF-8
/// are excluded rather than silently assigned invented text semantics.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddingAlignmentMetrics {
    pub aligned_tokens: usize,
    pub covered_bytes: usize,
    pub rmse: f64,
    pub mean_cosine: f64,
}

/// Trainable byte-to-Chimera input embedding alignment. A universal token's
/// embedding is the normalized sum of its byte rows; the rows are trained to
/// reproduce mean native BPE embeddings from a learned Keim checkpoint. The
/// resulting vector enters the existing Chimera stack through `step_embedding`.
#[derive(Debug, Clone)]
pub struct UniversalEmbeddingAlignment {
    pub hidden_dim: usize,
    byte_embeddings: Vec<f32>,
    trained_bytes: Vec<bool>,
}

impl UniversalEmbeddingAlignment {
    /// Fit the alignment using universal token pieces present in `training_texts`.
    /// The Keim model must already have learned weights and its native tokenizer.
    pub fn fit(
        model: &KeimModel,
        universal: &UniversalTokenizer,
        training_texts: &[String],
        epochs: usize,
        learning_rate: f32,
    ) -> Result<(Self, EmbeddingAlignmentMetrics), String> {
        let samples = collect_alignment_samples(model, universal, training_texts)?;
        if samples.is_empty() {
            return Err("no valid universal text pieces were available for alignment".into());
        }
        let hidden = model.cfg.hidden;
        let mut byte_embeddings = vec![0.0f32; 256 * hidden];
        let mut trained_bytes = vec![false; 256];

        // Initialize complete single-byte text pieces from the checkpoint's
        // learned embeddings; remaining rows are learned from merged pieces.
        for sample in &samples {
            if sample.bytes.len() == 1 {
                let byte = sample.bytes[0] as usize;
                byte_embeddings[byte * hidden..(byte + 1) * hidden].copy_from_slice(&sample.target);
            }
            for &byte in &sample.bytes {
                trained_bytes[byte as usize] = true;
            }
        }

        let rate = learning_rate.clamp(1e-5, 1.0);
        for _ in 0..epochs.max(1) {
            let mut gradient = vec![0.0f32; byte_embeddings.len()];
            let inv_n = 1.0 / samples.len() as f32;
            for sample in &samples {
                let mut prediction = vec![0.0f32; hidden];
                for &(byte, weight) in &sample.features {
                    let row = &byte_embeddings[byte * hidden..(byte + 1) * hidden];
                    for d in 0..hidden {
                        prediction[d] += weight * row[d];
                    }
                }
                for &(byte, weight) in &sample.features {
                    let row = byte * hidden;
                    for d in 0..hidden {
                        gradient[row + d] +=
                            2.0 * (prediction[d] - sample.target[d]) * weight * inv_n;
                    }
                }
            }
            for (parameter, grad) in byte_embeddings.iter_mut().zip(gradient) {
                *parameter -= rate * grad;
            }
        }

        let alignment = Self {
            hidden_dim: hidden,
            byte_embeddings,
            trained_bytes,
        };
        let metrics = alignment.evaluate(model, universal, training_texts)?;
        Ok((alignment, metrics))
    }

    /// Evaluate embedding transfer for all valid pieces in held-out text.
    pub fn evaluate(
        &self,
        model: &KeimModel,
        universal: &UniversalTokenizer,
        texts: &[String],
    ) -> Result<EmbeddingAlignmentMetrics, String> {
        let samples = collect_alignment_samples(model, universal, texts)?;
        Ok(self.metrics_for_samples(&samples))
    }

    pub fn trained_byte_count(&self) -> usize {
        self.trained_bytes
            .iter()
            .filter(|&&trained| trained)
            .count()
    }

    /// Number of distinct bytes in `bytes` whose aligned embedding rows were
    /// observed during fitting, paired with the number of distinct bytes.
    pub fn coverage_for_bytes(&self, bytes: &[u8]) -> (usize, usize) {
        let mut seen = [false; 256];
        for &byte in bytes {
            seen[byte as usize] = true;
        }
        let total = seen.iter().filter(|&&present| present).count();
        let covered = seen
            .iter()
            .zip(&self.trained_bytes)
            .filter(|(present, trained)| **present && **trained)
            .count();
        (covered, total)
    }

    /// Produce the aligned embedding for a universal text token ID. Reserved
    /// universal special IDs have no text embedding and return `None`.
    pub fn embedding_for_token(
        &self,
        universal: &UniversalTokenizer,
        token_id: u32,
    ) -> Option<Vec<f32>> {
        let bytes = universal.token_bytes(token_id);
        if bytes.is_empty() {
            return None;
        }
        let mut embedding = vec![0.0f32; self.hidden_dim];
        let scale = 1.0 / bytes.len() as f32;
        for &byte in bytes {
            let row = &self.byte_embeddings
                [byte as usize * self.hidden_dim..(byte as usize + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                embedding[d] += row[d] * scale;
            }
        }
        Some(embedding)
    }

    /// Feed one universal token embedding through the existing Chimera layers.
    pub fn step(
        &self,
        model: &KeimModel,
        universal: &UniversalTokenizer,
        state: &mut KeimState,
        token_id: u32,
    ) -> Option<Vec<f32>> {
        let embedding = self.embedding_for_token(universal, token_id)?;
        Some(model.step_embedding(state, &embedding))
    }

    fn metrics_for_samples(&self, samples: &[AlignmentSample]) -> EmbeddingAlignmentMetrics {
        if samples.is_empty() {
            return EmbeddingAlignmentMetrics::default();
        }
        let mut squared_error = 0.0f64;
        let mut cosine_sum = 0.0f64;
        let mut covered = [false; 256];
        for sample in samples {
            let mut prediction = vec![0.0f32; self.hidden_dim];
            for &(byte, weight) in &sample.features {
                let row =
                    &self.byte_embeddings[byte * self.hidden_dim..(byte + 1) * self.hidden_dim];
                for d in 0..self.hidden_dim {
                    prediction[d] += weight * row[d];
                }
            }
            let mut dot = 0.0f64;
            let mut pred_norm = 0.0f64;
            let mut target_norm = 0.0f64;
            for d in 0..self.hidden_dim {
                let p = prediction[d] as f64;
                let t = sample.target[d] as f64;
                squared_error += (p - t) * (p - t);
                dot += p * t;
                pred_norm += p * p;
                target_norm += t * t;
            }
            cosine_sum += dot / (pred_norm.sqrt() * target_norm.sqrt()).max(1e-12);
            for &byte in &sample.bytes {
                covered[byte as usize] = true;
            }
        }
        let dims = (samples.len() * self.hidden_dim) as f64;
        EmbeddingAlignmentMetrics {
            aligned_tokens: samples.len(),
            covered_bytes: covered.iter().filter(|&&seen| seen).count(),
            rmse: (squared_error / dims).sqrt(),
            mean_cosine: cosine_sum / samples.len() as f64,
        }
    }
}

struct AlignmentSample {
    bytes: Vec<u8>,
    features: Vec<(usize, f32)>,
    target: Vec<f32>,
}

fn collect_alignment_samples(
    model: &KeimModel,
    universal: &UniversalTokenizer,
    texts: &[String],
) -> Result<Vec<AlignmentSample>, String> {
    let tokenizer = model
        .tokenizer
        .as_ref()
        .ok_or_else(|| "Keim checkpoint has no native BPE tokenizer".to_string())?;
    let mut seen = HashSet::new();
    let mut samples = Vec::new();
    for text in texts {
        for id in universal.encode(text.as_bytes()) {
            if !seen.insert(id) {
                continue;
            }
            let bytes = universal.token_bytes(id);
            if bytes.is_empty() {
                continue;
            }
            let Ok(piece) = std::str::from_utf8(bytes) else {
                continue;
            };
            let native_ids = tokenizer.encode(piece);
            if native_ids.is_empty() {
                continue;
            }
            let mut target = vec![0.0f32; model.cfg.hidden];
            let mut count = 0usize;
            for native_id in native_ids {
                let Some(embedding) = model.token_embedding(native_id) else {
                    continue;
                };
                for (out, value) in target.iter_mut().zip(embedding) {
                    *out += value;
                }
                count += 1;
            }
            if count == 0 {
                continue;
            }
            for value in &mut target {
                *value /= count as f32;
            }
            let mut counts = [0u32; 256];
            for &byte in bytes {
                counts[byte as usize] += 1;
            }
            let len = bytes.len() as f32;
            let features = counts
                .iter()
                .enumerate()
                .filter_map(|(byte, &count)| (count > 0).then_some((byte, count as f32 / len)))
                .collect();
            samples.push(AlignmentSample {
                bytes: bytes.to_vec(),
                features,
                target,
            });
        }
    }
    Ok(samples)
}

/// Semantic class carried by a source model token ID. Identity is never
/// inferred from its printable spelling; the spelling remains diagnostic data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelSpecialKind {
    Control,
    EndOfGeneration,
    ControlAndEndOfGeneration,
}

/// A typed source-model token identity, scoped to a fingerprint of that
/// model's vocabulary. Numeric token IDs are not portable across artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelSpecialToken {
    pub model_fingerprint: u64,
    pub token_id: u32,
    pub kind: ModelSpecialKind,
}

/// Opaque model-native identity for an active ordinary token whose literal
/// bytes cannot be encoded by the shared Keim BPE. The raw bytes and source
/// ID are retained; no unknown-token substitution or semantic class is added.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelTokenIdentity {
    pub model_fingerprint: u64,
    pub token_id: u32,
    pub raw_bytes: Vec<u8>,
}

/// Inputs to the universal alignment layer keep literal text bytes distinct
/// from model-native control IDs, even when their display strings happen to
/// match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UniversalInputToken {
    TextBytes(Vec<u8>),
    ModelSpecial(ModelSpecialToken),
    ModelToken(ModelTokenIdentity),
}

/// Canonicalize ordinary text through the byte-lossless common vocabulary,
/// then map it into an existing checkpoint's BPE only when that mapping is
/// itself exact. This is for legacy BPE-target/training and alignment utilities;
/// migrated production inference uses `KeimModel::step_common_input` instead.
pub fn encode_common_text_for_chimera(
    tokenizer: &BpeTokenizer,
    text: &str,
) -> Result<Vec<usize>, String> {
    encode_common_input_for_chimera(
        &UniversalInputToken::TextBytes(text.as_bytes().to_vec()),
        tokenizer,
    )
}

/// Map a text event into native IDs for legacy BPE-target/training and alignment
/// utilities. This is not the production migrated input path. Typed
/// artifact-scoped controls/opaque tokens cannot be represented by this helper.
pub fn encode_common_input_for_chimera(
    input: &UniversalInputToken,
    tokenizer: &BpeTokenizer,
) -> Result<Vec<usize>, String> {
    let UniversalInputToken::TextBytes(bytes) = input else {
        return Err(match input {
            UniversalInputToken::ModelSpecial(_) => {
                "typed control/EOG input requires its artifact-scoped embedding bridge".into()
            }
            UniversalInputToken::ModelToken(_) => {
                "opaque model token requires its artifact-scoped embedding bridge".into()
            }
            UniversalInputToken::TextBytes(_) => unreachable!(),
        });
    };

    static COMMON_BYTE_TOKENIZER: OnceLock<UniversalTokenizer> = OnceLock::new();
    let common = COMMON_BYTE_TOKENIZER.get_or_init(UniversalTokenizer::byte_only);
    let common_ids = common.encode(bytes);
    let round_trip = common.decode(&common_ids);
    if round_trip.as_slice() != bytes.as_slice() {
        return Err("common byte representation failed exact round-trip validation".into());
    }
    let text = std::str::from_utf8(&round_trip).map_err(|_| {
        "checkpoint BPE accepts UTF-8 text only; raw bytes need a byte-embedding path".to_string()
    })?;
    let ids = tokenizer.encode(text);
    if tokenizer.decode(&ids).as_bytes() != bytes.as_slice() {
        return Err(
            "checkpoint BPE cannot represent this message losslessly; online learning was skipped rather than mapping text to <unk>".into(),
        );
    }
    Ok(ids)
}

#[derive(Debug, Clone)]
pub struct SourceEmbeddingPair {
    pub source: Vec<f32>,
    pub chimera_input: Vec<f32>,
    pub chimera_output: Vec<f32>,
}

/// In-sample fit diagnostics over the supplied tuning anchors. These are not
/// independent semantic or generalization metrics.
#[derive(Debug, Clone, Copy, Default)]
pub struct SourceAlignmentMetrics {
    pub tuning_samples: usize,
    pub tuning_input_cosine: f64,
    pub tuning_input_rmse: f64,
    pub tuning_output_cosine: f64,
    pub tuning_output_rmse: f64,
}

#[derive(Debug, Clone)]
struct LowRankProjection {
    source_dim: usize,
    target_dim: usize,
    rank: usize,
    down: Vec<f32>,
    up: Vec<f32>,
    target_norm: f32,
}

impl LowRankProjection {
    fn fit(
        pairs: &[(Vec<f32>, Vec<f32>)],
        rank: usize,
        epochs: usize,
        learning_rate: f32,
    ) -> Result<(Self, f64, f64), String> {
        let Some((source, target)) = pairs.first() else {
            return Err("source-token alignment has no training pairs".into());
        };
        let source_dim = source.len();
        let target_dim = target.len();
        let rank = rank.max(1).min(source_dim).min(target_dim);
        if source_dim == 0 || target_dim == 0 {
            return Err("source-token alignment has an empty embedding dimension".into());
        }
        if pairs.iter().any(|(source, target)| {
            source.len() != source_dim
                || target.len() != target_dim
                || source.iter().chain(target).any(|value| !value.is_finite())
        }) {
            return Err(
                "source-token alignment pairs have inconsistent or non-finite values".into(),
            );
        }

        let average_target_norm =
            pairs.iter().map(|(_, target)| l2_norm(target)).sum::<f32>() / pairs.len() as f32;
        if !average_target_norm.is_finite() || average_target_norm <= 1e-10 {
            return Err("source-token alignment targets have zero norm".into());
        }
        let mut down = vec![0.0; source_dim * rank];
        let mut up = vec![0.0; rank * target_dim];
        for (index, value) in down.iter_mut().enumerate() {
            *value =
                (((index as f32 + 1.0) * 0.754_877_7).sin()) * (1.0 / (source_dim as f32).sqrt());
        }
        for (index, value) in up.iter_mut().enumerate() {
            *value = (((index as f32 + 1.0) * 0.569_840_3).cos()) * 0.01;
        }

        let mut grad_down = vec![0.0; down.len()];
        let mut grad_up = vec![0.0; up.len()];
        let mut first_down = vec![0.0; down.len()];
        let mut second_down = vec![0.0; down.len()];
        let mut first_up = vec![0.0; up.len()];
        let mut second_up = vec![0.0; up.len()];
        let mut latent = vec![0.0; rank];
        let mut prediction = vec![0.0; target_dim];
        let mut latent_grad = vec![0.0; rank];
        let rate = learning_rate.clamp(1e-5, 0.02);
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const ADAM_EPSILON: f32 = 1e-8;
        for epoch in 0..epochs.max(1) {
            grad_down.fill(0.0);
            grad_up.fill(0.0);
            for (source, target) in pairs {
                let source_norm = l2_norm(source).max(1e-12);
                let target_norm = l2_norm(target).max(1e-12);
                latent.fill(0.0);
                prediction.fill(0.0);
                for r in 0..rank {
                    for d in 0..source_dim {
                        latent[r] += (source[d] / source_norm) * down[d * rank + r];
                    }
                }
                for d in 0..target_dim {
                    for r in 0..rank {
                        prediction[d] += latent[r] * up[r * target_dim + d];
                    }
                }
                latent_grad.fill(0.0);
                let inv = 2.0 / (pairs.len() * target_dim) as f32;
                for d in 0..target_dim {
                    let error = prediction[d] - target[d] / target_norm;
                    for r in 0..rank {
                        grad_up[r * target_dim + d] += error * latent[r] * inv;
                        latent_grad[r] += error * up[r * target_dim + d] * inv;
                    }
                }
                for d in 0..source_dim {
                    let normalized = source[d] / source_norm;
                    for r in 0..rank {
                        grad_down[d * rank + r] += normalized * latent_grad[r];
                    }
                }
            }
            let step = i32::try_from(epoch + 1).unwrap_or(i32::MAX);
            let first_correction = 1.0 - BETA1.powi(step);
            let second_correction = 1.0 - BETA2.powi(step);
            for index in 0..down.len() {
                first_down[index] = BETA1 * first_down[index] + (1.0 - BETA1) * grad_down[index];
                second_down[index] = BETA2 * second_down[index]
                    + (1.0 - BETA2) * grad_down[index] * grad_down[index];
                let first = first_down[index] / first_correction;
                let second = second_down[index] / second_correction;
                down[index] -= rate * first / (second.sqrt() + ADAM_EPSILON);
            }
            for index in 0..up.len() {
                first_up[index] = BETA1 * first_up[index] + (1.0 - BETA1) * grad_up[index];
                second_up[index] =
                    BETA2 * second_up[index] + (1.0 - BETA2) * grad_up[index] * grad_up[index];
                let first = first_up[index] / first_correction;
                let second = second_up[index] / second_correction;
                up[index] -= rate * first / (second.sqrt() + ADAM_EPSILON);
            }
        }
        let projection = Self {
            source_dim,
            target_dim,
            rank,
            down,
            up,
            target_norm: average_target_norm,
        };
        let (cosine, rmse) = projection.evaluate(pairs)?;
        Ok((projection, cosine, rmse))
    }

    fn project(&self, source: &[f32]) -> Option<Vec<f32>> {
        if source.len() != self.source_dim || source.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let norm = l2_norm(source);
        if norm <= 1e-12 {
            return None;
        }
        let mut latent = vec![0.0; self.rank];
        for r in 0..self.rank {
            for d in 0..self.source_dim {
                latent[r] += source[d] / norm * self.down[d * self.rank + r];
            }
        }
        let mut out = vec![0.0; self.target_dim];
        for d in 0..self.target_dim {
            for r in 0..self.rank {
                out[d] += latent[r] * self.up[r * self.target_dim + d];
            }
        }
        let output_norm = l2_norm(&out);
        if output_norm <= 1e-12 || !output_norm.is_finite() {
            return None;
        }
        let scale = self.target_norm / output_norm;
        for value in &mut out {
            *value *= scale;
        }
        Some(out)
    }

    fn evaluate(&self, pairs: &[(Vec<f32>, Vec<f32>)]) -> Result<(f64, f64), String> {
        if pairs.is_empty() {
            return Err("source-token alignment evaluation has no pairs".into());
        }
        let mut cosine_sum = 0.0;
        let mut squared_error = 0.0f64;
        let mut dimensions = 0usize;
        for (source, target) in pairs {
            let prediction = self
                .project(source)
                .ok_or("source-token projection produced an invalid vector")?;
            let target_norm = l2_norm(target).max(1e-12);
            let normalized_target = target
                .iter()
                .map(|value| value / target_norm)
                .collect::<Vec<_>>();
            cosine_sum += cosine_similarity(&prediction, &normalized_target);
            for (predicted, actual) in prediction.iter().zip(target) {
                let error = *predicted as f64 - *actual as f64;
                squared_error += error * error;
                dimensions += 1;
            }
        }
        Ok((
            cosine_sum / pairs.len() as f64,
            (squared_error / dimensions.max(1) as f64).sqrt(),
        ))
    }
}

const CENTERED_RIDGE_RELATIVE_ALPHA: f64 = 1.0;

#[derive(Debug, Clone)]
struct CenteredRidgeWorkspace {
    source_dim: usize,
    training_rows: usize,
    target_dim: usize,
    joint_target_dim: usize,
    source_mean: Vec<f64>,
    centered_source_rows: Vec<f64>,
    /// Joint dual coefficients, row-major [training row][input+output].
    coefficients: Vec<f64>,
    /// Equivalent source-to-target map, row-major [source dim][input+output].
    /// This folds the dual anchor sum once instead of recomputing it for
    /// every opaque model token at runtime.
    linear_projection: Vec<f64>,
}

#[derive(Debug, Clone)]
struct CenteredRidgeProjection {
    workspace: std::sync::Arc<CenteredRidgeWorkspace>,
    target_mean: Vec<f64>,
    target_offset: usize,
    average_target_norm: f64,
}

impl CenteredRidgeProjection {
    fn centered_source(&self, source_embedding: &[f32]) -> Option<Vec<f64>> {
        let workspace = &self.workspace;
        if source_embedding.len() != workspace.source_dim
            || source_embedding.iter().any(|value| !value.is_finite())
            || self.target_mean.len() != workspace.target_dim
        {
            return None;
        }
        let source_norm = source_embedding
            .iter()
            .map(|value| (*value as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        if !source_norm.is_finite() || source_norm <= 1e-12 {
            return None;
        }
        let centered_source = source_embedding
            .iter()
            .zip(&workspace.source_mean)
            .map(|(value, mean)| *value as f64 / source_norm - mean)
            .collect::<Vec<_>>();
        if centered_source.iter().any(|value| !value.is_finite()) {
            return None;
        }
        Some(centered_source)
    }

    fn project(&self, source_embedding: &[f32]) -> Option<Vec<f32>> {
        let workspace = &self.workspace;
        let centered_source = self.centered_source(source_embedding)?;
        let mut prediction = self.target_mean.clone();
        for (source_dimension, source_value) in centered_source.iter().enumerate() {
            let start = source_dimension * workspace.joint_target_dim + self.target_offset;
            let coefficients = &workspace.linear_projection[start..start + workspace.target_dim];
            for (value, coefficient) in prediction.iter_mut().zip(coefficients) {
                *value += source_value * coefficient;
            }
        }
        rescale_ridge_direction(&prediction, self.average_target_norm)
    }

    fn project_pair(
        input: &Self,
        output: &Self,
        source_embedding: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let workspace = &input.workspace;
        if !std::sync::Arc::ptr_eq(&input.workspace, &output.workspace)
            || input.target_offset != 0
            || output.target_offset != workspace.target_dim
        {
            return None;
        }
        let centered_source = input.centered_source(source_embedding)?;
        let mut input_prediction = input.target_mean.clone();
        let mut output_prediction = output.target_mean.clone();
        for (source_dimension, source_value) in centered_source.iter().enumerate() {
            let start = source_dimension * workspace.joint_target_dim;
            let coefficients =
                &workspace.linear_projection[start..start + workspace.joint_target_dim];
            for target in 0..workspace.target_dim {
                input_prediction[target] += source_value * coefficients[target];
                output_prediction[target] +=
                    source_value * coefficients[workspace.target_dim + target];
            }
        }
        Some((
            rescale_ridge_direction(&input_prediction, input.average_target_norm)?,
            rescale_ridge_direction(&output_prediction, output.average_target_norm)?,
        ))
    }
}

#[derive(Debug, Clone)]
enum AlignmentProjection {
    LowRank(LowRankProjection),
    CenteredRidge(CenteredRidgeProjection),
}

impl AlignmentProjection {
    fn project(&self, source_embedding: &[f32]) -> Option<Vec<f32>> {
        match self {
            Self::LowRank(projection) => projection.project(source_embedding),
            Self::CenteredRidge(projection) => projection.project(source_embedding),
        }
    }
}

fn ridge_unit(values: &[f32], label: &str) -> Result<(Vec<f64>, f64), String> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(format!("ridge {label} vector is empty or non-finite"));
    }
    let norm = values
        .iter()
        .map(|value| (*value as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(format!("ridge {label} vector has zero or non-finite norm"));
    }
    Ok((
        values.iter().map(|value| *value as f64 / norm).collect(),
        norm,
    ))
}

fn ridge_cholesky_factor(matrix: &[f64], dimension: usize) -> Result<Vec<f64>, String> {
    let expected = dimension
        .checked_mul(dimension)
        .ok_or_else(|| "ridge kernel dimension overflow".to_string())?;
    if dimension == 0 || matrix.len() != expected {
        return Err("ridge kernel has inconsistent dimensions".into());
    }
    let mut lower = vec![0.0f64; expected];
    for row in 0..dimension {
        for column in 0..=row {
            let mut value = matrix[row * dimension + column];
            for k in 0..column {
                value -= lower[row * dimension + k] * lower[column * dimension + k];
            }
            if row == column {
                if !value.is_finite() || value <= 0.0 {
                    return Err(format!("ridge Cholesky failed at diagonal {row}: {value}"));
                }
                lower[row * dimension + column] = value.sqrt();
            } else {
                lower[row * dimension + column] = value / lower[column * dimension + column];
            }
        }
    }
    Ok(lower)
}

fn ridge_cholesky_solve(
    lower: &[f64],
    right_hand_side: &mut [f64],
    rows: usize,
    columns: usize,
) -> Result<(), String> {
    if lower.len() != rows.saturating_mul(rows)
        || right_hand_side.len() != rows.saturating_mul(columns)
        || rows == 0
        || columns == 0
    {
        return Err("ridge solve has inconsistent dimensions".into());
    }
    for row in 0..rows {
        for column in 0..columns {
            let mut value = right_hand_side[row * columns + column];
            for k in 0..row {
                value -= lower[row * rows + k] * right_hand_side[k * columns + column];
            }
            right_hand_side[row * columns + column] = value / lower[row * rows + row];
        }
    }
    for row in (0..rows).rev() {
        for column in 0..columns {
            let mut value = right_hand_side[row * columns + column];
            for k in row + 1..rows {
                value -= lower[k * rows + row] * right_hand_side[k * columns + column];
            }
            right_hand_side[row * columns + column] = value / lower[row * rows + row];
        }
    }
    if right_hand_side.iter().any(|value| !value.is_finite()) {
        return Err("ridge solve produced non-finite coefficients".into());
    }
    Ok(())
}

fn rescale_ridge_direction(direction: &[f64], target_norm: f64) -> Option<Vec<f32>> {
    let predicted_norm = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if !predicted_norm.is_finite()
        || predicted_norm <= 1e-12
        || !target_norm.is_finite()
        || target_norm <= 0.0
    {
        return None;
    }
    let scale = target_norm / predicted_norm;
    let output = direction
        .iter()
        .map(|value| (value * scale) as f32)
        .collect::<Vec<_>>();
    output
        .iter()
        .all(|value| value.is_finite())
        .then_some(output)
}

fn fit_centered_ridge(
    tuning_pairs: &[SourceEmbeddingPair],
) -> Result<
    (
        CenteredRidgeProjection,
        CenteredRidgeProjection,
        SourceAlignmentMetrics,
    ),
    String,
> {
    if tuning_pairs.len() < 2 {
        return Err("centered ridge requires at least two production tuning anchors".into());
    }
    let source_dim = tuning_pairs[0].source.len();
    let target_dim = tuning_pairs[0].chimera_input.len();
    if source_dim == 0 || target_dim == 0 {
        return Err("ridge tuning anchors have an empty embedding dimension".into());
    }
    if tuning_pairs.iter().any(|pair| {
        pair.source.len() != source_dim
            || pair.chimera_input.len() != target_dim
            || pair.chimera_output.len() != target_dim
            || pair
                .source
                .iter()
                .chain(&pair.chimera_input)
                .chain(&pair.chimera_output)
                .any(|value| !value.is_finite())
    }) {
        return Err(
            "ridge tuning anchors have inconsistent dimensions or non-finite values".into(),
        );
    }

    let rows = tuning_pairs.len();
    let joint_target_dim = target_dim
        .checked_mul(2)
        .ok_or_else(|| "ridge target dimension overflow".to_string())?;
    let source_elements = rows
        .checked_mul(source_dim)
        .ok_or_else(|| "ridge source matrix dimension overflow".to_string())?;
    let target_elements = rows
        .checked_mul(joint_target_dim)
        .ok_or_else(|| "ridge target matrix dimension overflow".to_string())?;
    let mut normalized_sources = vec![0.0f64; source_elements];
    let mut centered_targets = vec![0.0f64; target_elements];
    let mut average_input_norm = 0.0;
    let mut average_output_norm = 0.0;
    for (row, pair) in tuning_pairs.iter().enumerate() {
        let (source, _) = ridge_unit(&pair.source, "source")?;
        let (input, input_norm) = ridge_unit(&pair.chimera_input, "input target")?;
        let (output, output_norm) = ridge_unit(&pair.chimera_output, "output target")?;
        normalized_sources[row * source_dim..(row + 1) * source_dim].copy_from_slice(&source);
        let start = row * joint_target_dim;
        centered_targets[start..start + target_dim].copy_from_slice(&input);
        centered_targets[start + target_dim..start + joint_target_dim].copy_from_slice(&output);
        average_input_norm += input_norm / rows as f64;
        average_output_norm += output_norm / rows as f64;
    }

    let mut source_mean = vec![0.0f64; source_dim];
    for row in 0..rows {
        for dimension in 0..source_dim {
            source_mean[dimension] +=
                normalized_sources[row * source_dim + dimension] / rows as f64;
        }
    }
    let mut centered_sources = normalized_sources;
    for row in 0..rows {
        for dimension in 0..source_dim {
            centered_sources[row * source_dim + dimension] -= source_mean[dimension];
        }
    }

    let mut target_mean = vec![0.0f64; joint_target_dim];
    for row in 0..rows {
        for dimension in 0..joint_target_dim {
            target_mean[dimension] +=
                centered_targets[row * joint_target_dim + dimension] / rows as f64;
        }
    }
    for row in 0..rows {
        for dimension in 0..joint_target_dim {
            centered_targets[row * joint_target_dim + dimension] -= target_mean[dimension];
        }
    }

    let kernel_elements = rows
        .checked_mul(rows)
        .ok_or_else(|| "ridge kernel dimension overflow".to_string())?;
    let mut kernel = vec![0.0f64; kernel_elements];
    let mut trace = 0.0;
    for left_row in 0..rows {
        let left = &centered_sources[left_row * source_dim..(left_row + 1) * source_dim];
        for right_row in 0..=left_row {
            let right = &centered_sources[right_row * source_dim..(right_row + 1) * source_dim];
            let dot = left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>();
            kernel[left_row * rows + right_row] = dot;
            kernel[right_row * rows + left_row] = dot;
            if left_row == right_row {
                trace += dot;
            }
        }
    }
    let mean_diagonal = trace / rows as f64;
    if !mean_diagonal.is_finite() || mean_diagonal <= 1e-12 {
        return Err("ridge centered source kernel has near-zero variance".into());
    }
    let lambda = CENTERED_RIDGE_RELATIVE_ALPHA * mean_diagonal;
    for row in 0..rows {
        kernel[row * rows + row] += lambda;
    }
    let factor = ridge_cholesky_factor(&kernel, rows)?;
    ridge_cholesky_solve(&factor, &mut centered_targets, rows, joint_target_dim)?;
    drop(factor);

    let mut input_cosine = 0.0;
    let mut output_cosine = 0.0;
    let mut input_squared_error = 0.0;
    let mut output_squared_error = 0.0;
    for (row, pair) in tuning_pairs.iter().enumerate() {
        let mut prediction = target_mean.clone();
        for train_row in 0..rows {
            // The Cholesky matrix has λ on its diagonal; prediction cross-
            // kernels must use the original, unregularized centered Gram.
            let cross_kernel =
                kernel[row * rows + train_row] - if row == train_row { lambda } else { 0.0 };
            let coefficients =
                &centered_targets[train_row * joint_target_dim..(train_row + 1) * joint_target_dim];
            for (value, coefficient) in prediction.iter_mut().zip(coefficients) {
                *value += cross_kernel * coefficient;
            }
        }
        let predicted_input =
            rescale_ridge_direction(&prediction[..target_dim], average_input_norm)
                .ok_or("centered ridge input projection is non-finite")?;
        let predicted_output =
            rescale_ridge_direction(&prediction[target_dim..], average_output_norm)
                .ok_or("centered ridge output projection is non-finite")?;
        input_cosine += cosine_similarity(&predicted_input, &pair.chimera_input);
        output_cosine += cosine_similarity(&predicted_output, &pair.chimera_output);
        for (predicted, target) in predicted_input.iter().zip(&pair.chimera_input) {
            input_squared_error += (*predicted as f64 - *target as f64).powi(2);
        }
        for (predicted, target) in predicted_output.iter().zip(&pair.chimera_output) {
            output_squared_error += (*predicted as f64 - *target as f64).powi(2);
        }
    }
    let dimensions = (rows * target_dim).max(1) as f64;
    let metrics = SourceAlignmentMetrics {
        tuning_samples: rows,
        tuning_input_cosine: input_cosine / rows as f64,
        tuning_input_rmse: (input_squared_error / dimensions).sqrt(),
        tuning_output_cosine: output_cosine / rows as f64,
        tuning_output_rmse: (output_squared_error / dimensions).sqrt(),
    };
    if [
        metrics.tuning_input_cosine,
        metrics.tuning_input_rmse,
        metrics.tuning_output_cosine,
        metrics.tuning_output_rmse,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err("centered ridge fit produced non-finite diagnostics".into());
    }
    let linear_elements = source_dim
        .checked_mul(joint_target_dim)
        .ok_or_else(|| "ridge linear projection dimension overflow".to_string())?;
    let mut linear_projection = vec![0.0f64; linear_elements];
    for row in 0..rows {
        let source_row = &centered_sources[row * source_dim..(row + 1) * source_dim];
        let coefficient_row =
            &centered_targets[row * joint_target_dim..(row + 1) * joint_target_dim];
        for (source_dimension, source_value) in source_row.iter().enumerate() {
            let start = source_dimension * joint_target_dim;
            for (value, coefficient) in linear_projection[start..start + joint_target_dim]
                .iter_mut()
                .zip(coefficient_row)
            {
                *value += source_value * coefficient;
            }
        }
    }
    drop(kernel);
    let workspace = std::sync::Arc::new(CenteredRidgeWorkspace {
        source_dim,
        training_rows: rows,
        target_dim,
        joint_target_dim,
        source_mean,
        centered_source_rows: centered_sources,
        coefficients: centered_targets,
        linear_projection,
    });
    let input = CenteredRidgeProjection {
        workspace: std::sync::Arc::clone(&workspace),
        target_mean: target_mean[..target_dim].to_vec(),
        target_offset: 0,
        average_target_norm: average_input_norm,
    };
    let output = CenteredRidgeProjection {
        workspace,
        target_mean: target_mean[target_dim..].to_vec(),
        target_offset: target_dim,
        average_target_norm: average_output_norm,
    };
    Ok((input, output, metrics))
}

/// Artifact-specific embedding projection trained from ordinary shared token
/// tuning anchors. Its reported diagnostics are in-sample fit metrics only;
/// they do not establish semantic generalization. Typed special-token inputs
/// and candidate readouts use exact source GGUF embedding rows, not spellings.
#[derive(Debug, Clone)]
pub struct ModelEmbeddingAlignment {
    pub model_fingerprint: u64,
    input: AlignmentProjection,
    output: AlignmentProjection,
    pub metrics: SourceAlignmentMetrics,
}

impl ModelEmbeddingAlignment {
    pub fn fit_tuning_only(
        model_fingerprint: u64,
        tuning_pairs: &[SourceEmbeddingPair],
        rank: usize,
        epochs: usize,
        learning_rate: f32,
    ) -> Result<Self, String> {
        if tuning_pairs.len() < rank.max(1) + 1 {
            return Err(format!(
                "source-token alignment needs at least {} shared tuning anchors, got {}",
                rank.max(1) + 1,
                tuning_pairs.len()
            ));
        }
        let make_input_pairs = |pairs: &[SourceEmbeddingPair]| {
            pairs
                .iter()
                .map(|pair| (pair.source.clone(), pair.chimera_input.clone()))
                .collect::<Vec<_>>()
        };
        let make_output_pairs = |pairs: &[SourceEmbeddingPair]| {
            pairs
                .iter()
                .map(|pair| (pair.source.clone(), pair.chimera_output.clone()))
                .collect::<Vec<_>>()
        };
        let input_pairs = make_input_pairs(tuning_pairs);
        let output_pairs = make_output_pairs(tuning_pairs);
        let (input, tuning_input_cosine, tuning_input_rmse) =
            LowRankProjection::fit(&input_pairs, rank, epochs, learning_rate)?;
        let (output, tuning_output_cosine, tuning_output_rmse) =
            LowRankProjection::fit(&output_pairs, rank, epochs, learning_rate)?;
        Ok(Self {
            model_fingerprint,
            input: AlignmentProjection::LowRank(input),
            output: AlignmentProjection::LowRank(output),
            metrics: SourceAlignmentMetrics {
                tuning_samples: tuning_pairs.len(),
                tuning_input_cosine,
                tuning_input_rmse,
                tuning_output_cosine,
                tuning_output_rmse,
            },
        })
    }

    /// Fit the selected centered ridge adapter from only the supplied
    /// production tuning anchors. The relative regularization alpha is fixed
    /// at the validation-selected value of 1.0.
    pub fn fit_tuning_ridge_only(
        model_fingerprint: u64,
        tuning_pairs: &[SourceEmbeddingPair],
    ) -> Result<Self, String> {
        let (input, output, metrics) = fit_centered_ridge(tuning_pairs)?;
        Ok(Self {
            model_fingerprint,
            input: AlignmentProjection::CenteredRidge(input),
            output: AlignmentProjection::CenteredRidge(output),
            metrics,
        })
    }

    pub fn input_for_special(
        &self,
        token: &ModelSpecialToken,
        source_embedding: &[f32],
    ) -> Option<Vec<f32>> {
        (token.model_fingerprint == self.model_fingerprint)
            .then(|| self.input.project(source_embedding))
            .flatten()
    }

    pub fn output_for_special(
        &self,
        token: &ModelSpecialToken,
        source_embedding: &[f32],
    ) -> Option<Vec<f32>> {
        (token.model_fingerprint == self.model_fingerprint)
            .then(|| self.output.project(source_embedding))
            .flatten()
    }

    pub fn input_for_model_token(
        &self,
        token: &ModelTokenIdentity,
        source_embedding: &[f32],
    ) -> Option<Vec<f32>> {
        (token.model_fingerprint == self.model_fingerprint)
            .then(|| self.input.project(source_embedding))
            .flatten()
    }

    pub fn output_for_model_token(
        &self,
        token: &ModelTokenIdentity,
        source_embedding: &[f32],
    ) -> Option<Vec<f32>> {
        (token.model_fingerprint == self.model_fingerprint)
            .then(|| self.output.project(source_embedding))
            .flatten()
    }

    pub fn input_output_for_special(
        &self,
        token: &ModelSpecialToken,
        source_embedding: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if token.model_fingerprint != self.model_fingerprint {
            return None;
        }
        self.project_pair(source_embedding)
    }

    pub fn input_output_for_model_token(
        &self,
        token: &ModelTokenIdentity,
        source_embedding: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if token.model_fingerprint != self.model_fingerprint {
            return None;
        }
        self.project_pair(source_embedding)
    }

    fn project_pair(&self, source_embedding: &[f32]) -> Option<(Vec<f32>, Vec<f32>)> {
        match (&self.input, &self.output) {
            (
                AlignmentProjection::CenteredRidge(input),
                AlignmentProjection::CenteredRidge(output),
            ) => CenteredRidgeProjection::project_pair(input, output, source_embedding),
            (input, output) => Some((
                input.project(source_embedding)?,
                output.project(source_embedding)?,
            )),
        }
    }
}

fn l2_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
    let dot = left
        .iter()
        .zip(right)
        .map(|(a, b)| *a as f64 * *b as f64)
        .sum::<f64>();
    let left_norm = left
        .iter()
        .map(|value| (*value as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let right_norm = right
        .iter()
        .map(|value| (*value as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    dot / (left_norm * right_norm).max(1e-12)
}

/// Cross-tokenizer adapter: the efficient option (Stanley, 2026-12-12).
/// Core BPE stays untouched. Per expert, only two small projections are
/// learned/stored:
/// - embed adapter: universal hidden (core_dim) -> expert hidden
///   (expert_dim), low-rank U(rank x expert) V(core x rank), identity-ish
///   mean-pool init for token rows;
/// - head adapter: expert logits -> universal logits via token mapping
///   (each expert token distributes to its universal ids), no learned
///   params, or low-rank projection expert_dim -> core_dim pre-head.
/// Byte fallback guarantees lossless transfer for any expert token/text.
#[derive(Debug, Clone)]
pub struct CrossTokenizerAdapter {
    pub expert_name: String,
    pub core_dim: usize,
    pub expert_dim: usize,
    pub rank: usize,
    /// [core_dim][rank] row-major.
    pub v: Vec<f32>,
    /// [rank][expert_dim] row-major.
    pub u: Vec<f32>,
    /// Expert token -> universal ids, cached mapping (u32 each + offsets).
    pub expert_to_uni: Vec<Vec<u32>>,
}

impl CrossTokenizerAdapter {
    /// Zero-init U => adapter is identity residual (hidden passes through
    /// truncated/padded to expert_dim); training learns the correction.
    pub fn new(
        uni: &UniversalTokenizer,
        expert: &ExpertVocab,
        core_dim: usize,
        expert_dim: usize,
        rank: usize,
    ) -> Self {
        let expert_to_uni = expert.tokens.iter().map(|t| uni.encode(t)).collect();
        Self {
            expert_name: expert.name.clone(),
            core_dim,
            expert_dim,
            rank,
            v: vec![0.0; core_dim * rank],
            u: vec![0.0; rank * expert_dim],
            expert_to_uni,
        }
    }

    /// Stored bytes: low-rank matrices f16 + cached token mapping.
    /// Mapping can be regenerated from vocabs, so report both.
    pub fn adapter_bytes(&self) -> (usize, usize) {
        let matrices = (self.v.len() + self.u.len()) * 2;
        let mapping: usize = self.expert_to_uni.iter().map(|ids| 2 + ids.len() * 4).sum();
        (matrices, mapping)
    }

    /// Core hidden -> expert hidden: residual identity (truncate/pad) +
    /// low-rank correction V then U.
    pub fn embed_forward(&self, core_hidden: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.expert_dim];
        for d in 0..self.core_dim.min(self.expert_dim) {
            out[d] = core_hidden.get(d).copied().unwrap_or(0.0);
        }
        if self.rank > 0 {
            let mut mid = vec![0.0f32; self.rank];
            for (i, &x) in core_hidden.iter().take(self.core_dim).enumerate() {
                for r in 0..self.rank {
                    mid[r] += x * self.v[i * self.rank + r];
                }
            }
            for r in 0..self.rank {
                for d in 0..self.expert_dim {
                    out[d] += mid[r] * self.u[r * self.expert_dim + d];
                }
            }
        }
        out
    }

    /// Expert logits -> universal logits: each expert token's logit is
    /// added to its first universal id (the token's entry point in
    /// universal space); max-aggregation avoids double counting.
    /// Byte-fallback tokens cover every universal byte id if present.
    pub fn head_to_universal(&self, expert_logits: &[f32], uni_vocab: usize) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; uni_vocab];
        for (eid, &logit) in expert_logits.iter().enumerate() {
            if let Some(ids) = self.expert_to_uni.get(eid) {
                if let Some(&first) = ids.first() {
                    let slot = &mut out[first as usize];
                    if logit > *slot {
                        *slot = logit;
                    }
                }
            }
        }
        out
    }

    /// Lossless text transfer core->expert and expert->core via bytes.
    pub fn transfer_to_expert(&self, expert: &ExpertVocab, bytes: &[u8]) -> (Vec<u32>, usize) {
        expert.encode_bytes(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_any_bytes_including_invalid_utf8() {
        let corpus = b"fn main() { println!(\"hello world\"); } // code and text ".repeat(50);
        let tok = UniversalTokenizer::train(&corpus, 1024, 2);
        let cases: Vec<Vec<u8>> = vec![
            b"hello world".to_vec(),
            "héllo 🌍 ünïcode".as_bytes().to_vec(),
            vec![0, 1, 2, 250, 251, 252, 253, 254, 255, 0, 128],
            (0..=255u8).collect(),
            Vec::new(),
            b"\xff\xfe invalid \x80\x81 utf8".to_vec(),
        ];
        for case in cases {
            assert_eq!(tok.decode(&tok.encode(&case)), case);
        }
    }

    #[test]
    fn byte_only_mode_covers_all_bytes_without_unknowns() {
        let tokenizer = UniversalTokenizer::byte_only();
        let all_bytes = (0..=255u8).collect::<Vec<_>>();
        let ids = tokenizer.encode(&all_bytes);
        assert_eq!(ids.len(), 256);
        assert_eq!(tokenizer.decode(&ids), all_bytes);
        for (byte, id) in ids.iter().enumerate() {
            assert_eq!(tokenizer.token_bytes(*id), &[byte as u8]);
        }
    }

    #[test]
    fn shared_text_bytes_map_losslessly_across_checkpoint_bpes() {
        let first = BpeTokenizer::train("alpha beta 🙂 alpha beta 🙂", 32, 2).unwrap();
        let second = BpeTokenizer::train("beta alpha 🙂 beta alpha 🙂", 32, 2).unwrap();
        let text = "alpha 🙂";
        let common = UniversalTokenizer::byte_only();
        let common_ids = common.encode(text.as_bytes());
        let first_ids = encode_common_text_for_chimera(&first, text).unwrap();
        let second_ids = encode_common_text_for_chimera(&second, text).unwrap();
        let first_common_ids = common.encode(first.decode(&first_ids).as_bytes());
        let second_common_ids = common.encode(second.decode(&second_ids).as_bytes());

        assert_eq!(common.decode(&common_ids), text.as_bytes());
        assert_eq!(first.decode(&first_ids).as_bytes(), text.as_bytes());
        assert_eq!(second.decode(&second_ids).as_bytes(), text.as_bytes());
        assert_eq!(first_common_ids, common_ids);
        assert_eq!(second_common_ids, common_ids);
    }

    #[test]
    fn common_text_adapter_rejects_native_unknown_token_loss() {
        let tokenizer = BpeTokenizer::train("plain text only", 16, 1).unwrap();
        let error = encode_common_text_for_chimera(&tokenizer, "🙂").unwrap_err();
        assert!(error.contains("losslessly"));
    }

    #[test]
    fn merges_shorten_and_training_is_deterministic() {
        let corpus = b"the quick brown fox jumps over the lazy dog. ".repeat(200);
        let a = UniversalTokenizer::train(&corpus, 2048, 2);
        let b = UniversalTokenizer::train(&corpus, 2048, 2);
        assert_eq!(a, b);
        assert!(a.vocab_size() > BASE_VOCAB);
        let byte_only = UniversalTokenizer::byte_only();
        assert!(a.encode(&corpus).len() < byte_only.encode(&corpus).len() / 2);
    }

    #[test]
    fn expert_mapping_round_trips_with_byte_fallback() {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        tokens.push(b"hello".to_vec());
        tokens.push(b" world".to_vec());
        tokens.push(b"fn ".to_vec());
        let expert = ExpertVocab::new("toy", tokens);
        let uni = UniversalTokenizer::train(b"hello world fn main hello world", 512, 1);
        let (ids, unk) = expert.encode_bytes(b"hello world!");
        assert_eq!(unk, 0);
        assert_eq!(ids.len(), 3); // "hello", " world", "!"
                                  // Expert -> universal -> bytes is lossless.
        for id in 0..expert.vocab_size() as u32 {
            let u = expert.to_universal(&uni, id);
            assert_eq!(uni.decode(&u), expert.tokens[id as usize]);
        }
        assert!(expert.anchor_fraction(&uni) > 0.0);
        assert!(expert.mean_universal_len(&uni) >= 1.0);
    }

    #[test]
    fn different_expert_vocabularies_share_one_lossless_universal_sequence() {
        let byte_tokens = || (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
        let mut qwen_like = byte_tokens();
        qwen_like.extend([b"hello ".to_vec(), b"world".to_vec()]);
        let mut gemma_like = byte_tokens();
        gemma_like.extend([
            b"he".to_vec(),
            b"llo".to_vec(),
            b" wor".to_vec(),
            b"ld".to_vec(),
        ]);
        let qwen = ExpertVocab::new("qwen-like", qwen_like);
        let gemma = ExpertVocab::new("gemma-like", gemma_like);
        let corpus = b"hello world multilingual bytes".repeat(20);
        let universal = UniversalTokenizer::train(&corpus, 512, 1);
        let input = b"hello world \xff\x80";

        let qwen_ids = qwen.encode_to_universal(&universal, input).unwrap();
        let gemma_ids = gemma.encode_to_universal(&universal, input).unwrap();
        assert_eq!(qwen_ids, gemma_ids);
        assert_eq!(universal.decode(&qwen_ids), input);

        let no_byte_fallback =
            ExpertVocab::new("incomplete", vec![b"hello ".to_vec(), b"world".to_vec()]);
        assert!(no_byte_fallback
            .encode_to_universal(&universal, input)
            .is_err());
    }

    #[test]
    fn expert_without_byte_fallback_counts_unk() {
        let expert = ExpertVocab::new("tiny", vec![b"ab".to_vec(), b"cd".to_vec()]);
        let (ids, unk) = expert.encode_bytes(b"abxcd");
        assert_eq!(ids.len(), 2);
        assert_eq!(unk, 1);
    }

    #[test]
    fn healing_backtracks_to_extendable_suffix() {
        let corpus = b"hello world, hello there, hello again ".repeat(20);
        let tok = UniversalTokenizer::train(&corpus, 1024, 2);
        let (prefix, suffix) = tok.heal(b"say hel");
        assert!(!suffix.is_empty());
        assert!(b"say hel".ends_with(&suffix));
        assert_eq!(
            tok.decode(&prefix),
            b"say hel"[..b"say hel".len() - suffix.len()].to_vec()
        );
        let conts = tok.continuations(&suffix);
        assert!(!conts.is_empty());
        assert!(conts
            .iter()
            .all(|&id| tok.token_bytes(id).starts_with(&suffix)));
    }

    #[test]
    fn union_and_stitching_math() {
        let a = ExpertVocab::new("a", vec![b"x".to_vec(), b"y".to_vec()]);
        let b = ExpertVocab::new("b", vec![b"y".to_vec(), b"z".to_vec()]);
        assert_eq!(union_vocab(&[a, b]), (3, 4));
        let (full, lowrank, mean_pool) = stitching_cost(2048, 192, 4096, 32);
        assert_eq!(full, 192 * 4096 * 2);
        assert!(lowrank < full);
        assert_eq!(mean_pool, 0);
    }

    #[test]
    fn cross_tokenizer_adapter_identity_and_bytes() {
        let uni = UniversalTokenizer::train(b"hello world hello", 512, 1);
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        tokens.push(b"hello".to_vec());
        let expert = ExpertVocab::new("toy", tokens);
        let adapter = CrossTokenizerAdapter::new(&uni, &expert, 192, 576, 32);
        // Zero-init: residual identity truncate/pad.
        let hidden: Vec<f32> = (0..192).map(|i| i as f32).collect();
        let out = adapter.embed_forward(&hidden);
        assert_eq!(out.len(), 576);
        assert_eq!(&out[..192], &hidden[..]);
        assert!(out[192..].iter().all(|&x| x == 0.0));
        let (matrices, mapping) = adapter.adapter_bytes();
        assert_eq!(matrices, (192 * 32 + 32 * 576) * 2);
        assert!(mapping > 0);
        // Head mapping: expert "hello" logit lands on universal first id.
        let mut logits = vec![f32::NEG_INFINITY; expert.vocab_size()];
        logits[256] = 5.0;
        let uni_logits = adapter.head_to_universal(&logits, uni.vocab_size());
        assert_eq!(
            uni_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            5.0
        );
        // Lossless transfer with byte fallback.
        let (ids, unk) = adapter.transfer_to_expert(&expert, "héllo 🌍".as_bytes());
        assert_eq!(unk, 0);
        assert!(!ids.is_empty());
    }

    #[test]
    fn mean_pool_embedding_init() {
        let uni = UniversalTokenizer::byte_only();
        let expert = ExpertVocab::new("toy", vec![b"ab".to_vec()]);
        let dim = 2;
        let mut emb = vec![0.0f32; uni.vocab_size() * dim];
        emb[(BYTE_OFFSET as usize + b'a' as usize) * dim] = 2.0;
        emb[(BYTE_OFFSET as usize + b'b' as usize) * dim] = 4.0;
        let out = mean_pool_embeddings(&uni, &expert, &emb, dim);
        assert_eq!(out[0], 3.0);
    }

    #[test]
    fn model_scoped_typed_tokens_use_trained_source_projection() {
        let pairs = (0..32)
            .map(|sample| {
                let source = (0..12)
                    .map(|dim| (((sample + 1) * (dim + 3)) as f32 * 0.173).sin())
                    .collect::<Vec<_>>();
                let target = (0..6)
                    .map(|dim| source[dim] * 0.7 + source[(dim + 4) % source.len()] * 0.3)
                    .collect::<Vec<_>>();
                SourceEmbeddingPair {
                    source,
                    chimera_input: target.clone(),
                    chimera_output: target.iter().map(|value| value * 0.5).collect(),
                }
            })
            .collect::<Vec<_>>();
        let alignment = ModelEmbeddingAlignment::fit_tuning_only(77, &pairs, 4, 80, 0.01).unwrap();
        assert_eq!(alignment.metrics.tuning_samples, 32);
        assert!(alignment.metrics.tuning_input_cosine.is_finite());
        assert!(alignment.metrics.tuning_output_cosine.is_finite());
        // This synthetic in-sample check exercises optimizer convergence only;
        // it is not semantic-generalization evidence for a GGUF artifact.
        assert!(alignment.metrics.tuning_input_cosine > 0.8);
        assert!(alignment.metrics.tuning_output_cosine > 0.8);
        let typed = ModelSpecialToken {
            model_fingerprint: 77,
            token_id: 9,
            kind: ModelSpecialKind::EndOfGeneration,
        };
        let text = UniversalInputToken::TextBytes(b"<|end|>".to_vec());
        let special = UniversalInputToken::ModelSpecial(typed.clone());
        assert_ne!(text, special);
        assert_eq!(
            alignment
                .input_for_special(&typed, &pairs[0].source)
                .unwrap()
                .len(),
            6
        );
        assert_eq!(
            alignment
                .output_for_special(&typed, &pairs[0].source)
                .unwrap()
                .len(),
            6
        );
        let (paired_input, paired_output) = alignment
            .input_output_for_special(&typed, &pairs[0].source)
            .unwrap();
        assert_eq!(
            paired_input,
            alignment
                .input_for_special(&typed, &pairs[0].source)
                .unwrap()
        );
        assert_eq!(
            paired_output,
            alignment
                .output_for_special(&typed, &pairs[0].source)
                .unwrap()
        );
        let wrong_artifact = ModelSpecialToken {
            model_fingerprint: 78,
            ..typed
        };
        assert!(alignment
            .input_for_special(&wrong_artifact, &pairs[0].source)
            .is_none());

        let opaque = ModelTokenIdentity {
            model_fingerprint: 77,
            token_id: 10,
            raw_bytes: vec![0x23, 0xff, 0x00],
        };
        let opaque_input = UniversalInputToken::ModelToken(opaque.clone());
        assert_eq!(opaque.raw_bytes, vec![0x23, 0xff, 0x00]);
        assert_ne!(
            opaque_input,
            UniversalInputToken::TextBytes(opaque.raw_bytes.clone())
        );
        assert_eq!(
            alignment
                .input_for_model_token(&opaque, &pairs[0].source)
                .unwrap()
                .len(),
            6
        );
        assert_eq!(
            alignment
                .output_for_model_token(&opaque, &pairs[0].source)
                .unwrap()
                .len(),
            6
        );
        let wrong_model_token = ModelTokenIdentity {
            model_fingerprint: 78,
            ..opaque
        };
        assert!(alignment
            .input_for_model_token(&wrong_model_token, &pairs[0].source)
            .is_none());
        assert!(alignment
            .output_for_model_token(&wrong_model_token, &pairs[0].source)
            .is_none());
    }

    #[test]
    fn centered_ridge_fit_is_deterministic_finite_and_uses_only_supplied_rows() {
        let all_pairs = synthetic_ridge_pairs(10, 0);
        let training_pairs = all_pairs[..7].to_vec();
        let first = ModelEmbeddingAlignment::fit_tuning_ridge_only(91, &training_pairs).unwrap();
        let second = ModelEmbeddingAlignment::fit_tuning_ridge_only(91, &training_pairs).unwrap();
        assert_eq!(first.metrics.tuning_samples, training_pairs.len());
        assert_eq!(
            first.metrics.tuning_input_cosine,
            second.metrics.tuning_input_cosine
        );
        assert_eq!(
            first.metrics.tuning_output_cosine,
            second.metrics.tuning_output_cosine
        );
        assert!([
            first.metrics.tuning_input_cosine,
            first.metrics.tuning_input_rmse,
            first.metrics.tuning_output_cosine,
            first.metrics.tuning_output_rmse,
        ]
        .iter()
        .all(|value| value.is_finite()));
        let probe = &training_pairs[2].source;
        let projected_input = first.input.project(probe).unwrap();
        let projected_output = first.output.project(probe).unwrap();
        let reference_input = reference_centered_ridge_projection(&first.input, probe);
        let reference_output = reference_centered_ridge_projection(&first.output, probe);
        for (actual, reference) in projected_input.iter().zip(reference_input) {
            assert!((actual - reference).abs() < 1e-9);
        }
        for (actual, reference) in projected_output.iter().zip(reference_output) {
            assert!((actual - reference).abs() < 1e-9);
        }
        let (paired_input, paired_output) = first.project_pair(probe).unwrap();
        assert_eq!(paired_input, projected_input);
        assert_eq!(paired_output, projected_output);
        assert_eq!(projected_input, second.input.project(probe).unwrap());
        assert_eq!(projected_output, second.output.project(probe).unwrap());
        assert!(projected_input.iter().all(|value| value.is_finite()));
        assert!(projected_output.iter().all(|value| value.is_finite()));
        let token = ModelTokenIdentity {
            model_fingerprint: 91,
            token_id: 7,
            raw_bytes: b"opaque".to_vec(),
        };
        let (typed_input, typed_output) =
            first.input_output_for_model_token(&token, probe).unwrap();
        assert_eq!(typed_input, paired_input);
        assert_eq!(typed_output, paired_output);

        let mut input_cosine = 0.0;
        let mut output_cosine = 0.0;
        let mut input_squared_error = 0.0;
        let mut output_squared_error = 0.0;
        for pair in &training_pairs {
            let predicted_input = first.input.project(&pair.source).unwrap();
            let predicted_output = first.output.project(&pair.source).unwrap();
            input_cosine += cosine_similarity(&predicted_input, &pair.chimera_input);
            output_cosine += cosine_similarity(&predicted_output, &pair.chimera_output);
            for (predicted, target) in predicted_input.iter().zip(&pair.chimera_input) {
                input_squared_error += (*predicted as f64 - *target as f64).powi(2);
            }
            for (predicted, target) in predicted_output.iter().zip(&pair.chimera_output) {
                output_squared_error += (*predicted as f64 - *target as f64).powi(2);
            }
        }
        let sample_count = training_pairs.len() as f64;
        let dimension_count = (training_pairs.len() * training_pairs[0].chimera_input.len()) as f64;
        assert!((first.metrics.tuning_input_cosine - input_cosine / sample_count).abs() < 1e-12);
        assert!((first.metrics.tuning_output_cosine - output_cosine / sample_count).abs() < 1e-12);
        assert!(
            (first.metrics.tuning_input_rmse - (input_squared_error / dimension_count).sqrt())
                .abs()
                < 1e-12
        );
        assert!(
            (first.metrics.tuning_output_rmse - (output_squared_error / dimension_count).sqrt())
                .abs()
                < 1e-12
        );

        // Mutating rows outside the supplied training slice cannot affect a
        // fit. If appended, those rows are counted and become training input.
        let mut changed_heldout = all_pairs[7..].to_vec();
        for pair in &mut changed_heldout {
            pair.source.iter_mut().for_each(|value| *value *= 7.0);
            pair.chimera_input
                .iter_mut()
                .for_each(|value| *value *= -5.0);
            pair.chimera_output
                .iter_mut()
                .for_each(|value| *value *= 3.0);
        }
        let still_training_only =
            ModelEmbeddingAlignment::fit_tuning_ridge_only(91, &training_pairs).unwrap();
        assert_eq!(
            projected_input,
            still_training_only.input.project(probe).unwrap()
        );
        let mut explicitly_extended = training_pairs.clone();
        explicitly_extended.extend(changed_heldout);
        let extended =
            ModelEmbeddingAlignment::fit_tuning_ridge_only(91, &explicitly_extended).unwrap();
        assert_eq!(extended.metrics.tuning_samples, explicitly_extended.len());
        assert_ne!(projected_input, extended.input.project(probe).unwrap());
    }

    fn reference_centered_ridge_projection(
        alignment: &AlignmentProjection,
        source_embedding: &[f32],
    ) -> Vec<f32> {
        let AlignmentProjection::CenteredRidge(projection) = alignment else {
            panic!("expected centered ridge projection");
        };
        let workspace = &projection.workspace;
        let centered_source = projection.centered_source(source_embedding).unwrap();
        let mut prediction = projection.target_mean.clone();
        for row in 0..workspace.training_rows {
            let source_row = &workspace.centered_source_rows
                [row * workspace.source_dim..(row + 1) * workspace.source_dim];
            let cross_kernel = centered_source
                .iter()
                .zip(source_row)
                .map(|(left, right)| left * right)
                .sum::<f64>();
            let start = row * workspace.joint_target_dim + projection.target_offset;
            let coefficients = &workspace.coefficients[start..start + workspace.target_dim];
            for (value, coefficient) in prediction.iter_mut().zip(coefficients) {
                *value += cross_kernel * coefficient;
            }
        }
        rescale_ridge_direction(&prediction, projection.average_target_norm).unwrap()
    }

    fn synthetic_ridge_pairs(rows: usize, offset: usize) -> Vec<SourceEmbeddingPair> {
        (offset..offset + rows)
            .map(|sample| {
                let source = (0..8)
                    .map(|dimension| {
                        let phase = (sample + 1) as f32 * (dimension + 2) as f32;
                        (phase * 0.173).sin() + (phase * 0.071 + 0.2).cos() * 0.2
                    })
                    .collect::<Vec<_>>();
                let chimera_input = (0..4)
                    .map(|dimension| {
                        source[dimension] * 0.7 + source[(dimension + 3) % 8] * 0.3 + 0.01
                    })
                    .collect::<Vec<_>>();
                let chimera_output = (0..4)
                    .map(|dimension| {
                        source[dimension] * 0.25 - source[(dimension + 5) % 8] * 0.75 - 0.02
                    })
                    .collect::<Vec<_>>();
                SourceEmbeddingPair {
                    source,
                    chimera_input,
                    chimera_output,
                }
            })
            .collect()
    }
}
