//! Universal tokenizer layer for Orion-Synthexis (spike).
//!
//! KeimKern core remains BPE token-level (Stanley's decision; byte-level is
//! Orion by STANBEYOND, a separate project). This module is the *common
//! currency* layer above the core: a byte-lossless universal vocabulary that
//! any expert tokenizer (Gemma/Qwen/LFM/...) can map into and out of, so the
//! conductor, cascade, TTT bridge and adapters share one token space instead
//! of N incompatible ones.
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
//! Standalone module (not yet wired into lib.rs while parallel rounds own
//! it); tests run via `rustc --test src/universal_tokenizer.rs`.

use std::collections::{HashMap, HashSet};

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
        Self { tokens, merges, ranks, token_ids }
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
        let max_suffix = self.tokens.iter().map(|t| t.len()).max().unwrap_or(1).min(prompt.len());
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
        let ids: HashMap<Vec<u8>, u32> =
            tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let max_token_len = tokens.iter().map(|t| t.len()).max().unwrap_or(0);
        let has_byte_fallback = (0..=255u8).all(|b| ids.contains_key(&vec![b][..]));
        Self { name: name.to_string(), tokens, ids, max_token_len, has_byte_fallback }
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

    /// Fraction of expert tokens whose byte string exists verbatim as a
    /// universal token (anchor tokens for embedding alignment).
    pub fn anchor_fraction(&self, uni: &UniversalTokenizer) -> f64 {
        if self.tokens.is_empty() {
            return 0.0;
        }
        let anchors = self.tokens.iter().filter(|t| uni.token_ids.contains_key(*t)).count();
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
pub fn stitching_cost(core_vocab: usize, core_dim: usize, expert_dim: usize, rank: usize) -> (usize, usize, usize) {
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
    pub fn new(uni: &UniversalTokenizer, expert: &ExpertVocab, core_dim: usize, expert_dim: usize, rank: usize) -> Self {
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
        assert_eq!(tok.decode(&prefix), b"say hel"[..b"say hel".len() - suffix.len()].to_vec());
        let conts = tok.continuations(&suffix);
        assert!(!conts.is_empty());
        assert!(conts.iter().all(|&id| tok.token_bytes(id).starts_with(&suffix)));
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
        assert_eq!(uni_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max), 5.0);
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
}
