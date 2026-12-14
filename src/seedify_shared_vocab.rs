//! Shared-vocabulary / product-VQ / context-entropy prototypes.
//!
//! Measured motivation (docs/seedify-shared-vocab-vq.md, 2026-12-12):
//! - Exact embedding dedup across the 18 seedified library files saves
//!   0 bytes (503 MB of embedding payload, no identical tensor, not even
//!   tied emb/head pairs or LFM2/LFM2-VL forks). Swapping a same-shape
//!   sibling's embedding into SmolLM2-135M (SmolLM-135M emb, cos 0.031)
//!   destroys generation (NLL 36.5). Canonical-embedding sharing is
//!   therefore only sound as (a) exact content-addressed dedup, or
//!   (b) canonical + per-model adapter, never as a bare swap.
//! - Vocab pruning is bounded by embedding fraction and by coverage:
//!   keep-16k of SmolLM2's 49k vocab covers 90.9% of generic-English
//!   target tokens; output-side masking alone *lowers* PPL on covered
//!   targets (renormalization), the cost is lost tokens, not PPL.
//! - Product VQ at 3 bpw is implemented here for rate-distortion
//!   comparison against seed3/scalar3 (numbers in the doc).
//! - Context entropy beyond v3 order-0: measured cross-entropy gains
//!   are ~0.5% relative (scale|candidate, coeff|scale-bucket+prev-coeff);
//!   the bigger gap is v3's adaptive coder (0.910) vs order-0 ideal
//!   (~0.888 on embedding payloads). This module implements the context
//!   coder so the gain is real, not just estimated.
//!
//! Standalone (no crate deps): test with
//! `rustc --test src/seedify_shared_vocab.rs`. lib.rs/CLI wiring is
//! deferred while parallel rounds edit those files.

use std::collections::HashMap;

// ------------------------------------------------- range coder (as v3)
pub struct RangeEncoder {
    low: u32,
    high: u32,
    pending: u64,
    out: Vec<u8>,
    cur: u8,
    nbits: u32,
}
impl RangeEncoder {
    pub fn new() -> Self {
        RangeEncoder {
            low: 0,
            high: 0xffff_ffff,
            pending: 0,
            out: Vec::new(),
            cur: 0,
            nbits: 0,
        }
    }
    fn bit(&mut self, b: u8) {
        self.cur = (self.cur << 1) | b;
        self.nbits += 1;
        if self.nbits == 8 {
            self.out.push(self.cur);
            self.cur = 0;
            self.nbits = 0;
        }
    }
    fn bit_plus_pending(&mut self, b: u8) {
        self.bit(b);
        for _ in 0..self.pending {
            self.bit(b ^ 1);
        }
        self.pending = 0;
    }
    pub fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = self.low + ((range * (cum + freq) as u64 / total as u64) - 1) as u32;
        self.low = self.low + (range * cum as u64 / total as u64) as u32;
        loop {
            if self.high < 0x8000_0000 {
                self.bit_plus_pending(0);
            } else if self.low >= 0x8000_0000 {
                self.bit_plus_pending(1);
                self.low -= 0x8000_0000;
                self.high -= 0x8000_0000;
            } else if self.low >= 0x4000_0000 && self.high < 0xc000_0000 {
                self.pending += 1;
                self.low -= 0x4000_0000;
                self.high -= 0x4000_0000;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }
    pub fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < 0x4000_0000 {
            self.bit_plus_pending(0);
        } else {
            self.bit_plus_pending(1);
        }
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.out.push(self.cur);
        }
        self.out
    }
}
pub struct RangeDecoder<'a> {
    low: u32,
    high: u32,
    code: u32,
    data: &'a [u8],
    bitpos: usize,
}
impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = RangeDecoder {
            low: 0,
            high: 0xffff_ffff,
            code: 0,
            data,
            bitpos: 0,
        };
        for _ in 0..32 {
            d.code = (d.code << 1) | d.next_bit() as u32;
        }
        d
    }
    fn next_bit(&mut self) -> u8 {
        let byte = self.data.get(self.bitpos / 8).copied().unwrap_or(0);
        let b = (byte >> (7 - (self.bitpos % 8))) & 1;
        self.bitpos += 1;
        b
    }
    pub fn decode_cum(&mut self, total: u32) -> u32 {
        let range = self.high as u64 - self.low as u64 + 1;
        (((self.code as u64 - self.low as u64 + 1) * total as u64 - 1) / range) as u32
    }
    pub fn update(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = self.low + ((range * (cum + freq) as u64 / total as u64) - 1) as u32;
        self.low = self.low + (range * cum as u64 / total as u64) as u32;
        loop {
            if self.high < 0x8000_0000 {
            } else if self.low >= 0x8000_0000 {
                self.low -= 0x8000_0000;
                self.high -= 0x8000_0000;
                self.code -= 0x8000_0000;
            } else if self.low >= 0x4000_0000 && self.high < 0xc000_0000 {
                self.low -= 0x4000_0000;
                self.high -= 0x4000_0000;
                self.code -= 0x4000_0000;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | self.next_bit() as u32;
        }
    }
}

/// Adaptive model with `contexts` independent frequency tables.
pub struct ContextModel {
    pub alphabet: usize,
    freq: Vec<Vec<u32>>,
    total: Vec<u32>,
}
impl ContextModel {
    pub fn new(alphabet: usize, contexts: usize) -> Self {
        ContextModel {
            alphabet,
            freq: vec![vec![1; alphabet]; contexts],
            total: vec![alphabet as u32; contexts],
        }
    }
    fn bump(&mut self, ctx: usize, sym: usize) {
        self.freq[ctx][sym] += 16;
        self.total[ctx] += 16;
        if self.total[ctx] > 1 << 14 {
            self.total[ctx] = 0;
            for f in &mut self.freq[ctx] {
                *f = (*f + 1) >> 1;
                self.total[ctx] += *f;
            }
        }
    }
    pub fn encode_sym(&mut self, enc: &mut RangeEncoder, ctx: usize, sym: usize) {
        let cum: u32 = self.freq[ctx][..sym].iter().sum();
        enc.encode(cum, self.freq[ctx][sym], self.total[ctx]);
        self.bump(ctx, sym);
    }
    pub fn decode_sym(&mut self, dec: &mut RangeDecoder, ctx: usize) -> usize {
        let cum = dec.decode_cum(self.total[ctx]);
        let (mut acc, mut sym) = (0u32, 0usize);
        while acc + self.freq[ctx][sym] <= cum {
            acc += self.freq[ctx][sym];
            sym += 1;
        }
        dec.update(acc, self.freq[ctx][sym], self.total[ctx]);
        self.bump(ctx, sym);
        sym
    }
}

// ------------------------------------------- context entropy for v2 payload
/// Lossless context-coded v2 payload (6-byte blocks: candidate, scale,
/// 8 coefficient nibbles). Contexts, chosen from measured conditional
/// entropies on real library payloads (doc table):
/// - candidate: order-0 (near-uniform by seed-search design; spatial
///   context only helped one Q8-sourced file, not general);
/// - scale: context = candidate (gain 0.09-0.28 bits/block);
/// - coefficient j: context = (scale>>5, previous coefficient in block)
///   (128 contexts; gain ~0.10-0.17 bits/block over order-0).
/// Blob: u32 coded_len + one interleaved range-coded stream (symbols in
/// block order so contexts are causal). Measured ideal: ~42.4-42.6
/// bits/block (factor ~0.885) vs v3 order-0 ideal ~42.7 (0.888-0.890)
/// and v3 shipped adaptive factor 0.910.
pub fn context_compress_payload(payload: &[u8]) -> Vec<u8> {
    let blocks = payload.len() / 6;
    let mut cand_m = ContextModel::new(256, 1);
    let mut scale_m = ContextModel::new(256, 256);
    let mut coeff_m = ContextModel::new(16, 128);
    let mut enc = RangeEncoder::new();
    for b in 0..blocks {
        let p = &payload[b * 6..b * 6 + 6];
        let (cand, scale) = (p[0] as usize, p[1] as usize);
        cand_m.encode_sym(&mut enc, 0, cand);
        scale_m.encode_sym(&mut enc, cand, scale);
        let mut prev = 0usize;
        for j in 0..8 {
            let q = if j % 2 == 0 {
                (p[2 + j / 2] & 15) as usize
            } else {
                (p[2 + j / 2] >> 4) as usize
            };
            coeff_m.encode_sym(&mut enc, (scale >> 5) * 16 + prev, q);
            prev = q;
        }
    }
    let coded = enc.finish();
    let mut out = Vec::with_capacity(4 + coded.len());
    out.extend_from_slice(&(coded.len() as u32).to_le_bytes());
    out.extend_from_slice(&coded);
    out
}
pub fn context_decompress_payload(blob: &[u8], blocks: usize) -> Result<Vec<u8>, String> {
    if blob.len() < 4 {
        return Err("shared_vocab: truncated blob".into());
    }
    let len = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    if 4 + len > blob.len() {
        return Err("shared_vocab: truncated stream".into());
    }
    let mut dec = RangeDecoder::new(&blob[4..4 + len]);
    let mut cand_m = ContextModel::new(256, 1);
    let mut scale_m = ContextModel::new(256, 256);
    let mut coeff_m = ContextModel::new(16, 128);
    let mut out = vec![0u8; blocks * 6];
    for b in 0..blocks {
        let cand = cand_m.decode_sym(&mut dec, 0);
        let scale = scale_m.decode_sym(&mut dec, cand);
        out[b * 6] = cand as u8;
        out[b * 6 + 1] = scale as u8;
        let mut prev = 0usize;
        for j in 0..8 {
            let q = coeff_m.decode_sym(&mut dec, (scale >> 5) * 16 + prev);
            if j % 2 == 0 {
                out[b * 6 + 2 + j / 2] |= q as u8;
            } else {
                out[b * 6 + 2 + j / 2] |= (q as u8) << 4;
            }
            prev = q;
        }
    }
    Ok(out)
}

// -------------------------------------- content-addressed embedding store
fn fnv1a(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// One embedding (or head) tensor payload, keyed by content. Models that
/// share a vocab *and* an identical embedding payload reference the same
/// blob; same-vocab-but-different-embedding models (the measured norm:
/// cos ~0.03 between generations) intern distinct blobs and save
/// nothing — the store makes that accounting exact instead of assumed.
pub struct EmbeddingStore {
    pub blobs: Vec<Vec<u8>>,
    pub shapes: Vec<(usize, usize)>, // (vocab, hidden) per blob
    pub refs: Vec<u32>,
    map: HashMap<(u64, usize, usize), Vec<usize>>,
    pub bytes_saved: u64,
    pub bytes_interned: u64,
}
impl EmbeddingStore {
    pub fn new() -> Self {
        EmbeddingStore {
            blobs: Vec::new(),
            shapes: Vec::new(),
            refs: Vec::new(),
            map: HashMap::new(),
            bytes_saved: 0,
            bytes_interned: 0,
        }
    }
    /// Intern an embedding payload; returns blob id. Byte-identical
    /// payloads with the same shape reuse the existing blob.
    pub fn intern(&mut self, vocab: usize, hidden: usize, payload: &[u8]) -> usize {
        self.bytes_interned += payload.len() as u64;
        let key = (fnv1a(payload), vocab, hidden);
        if let Some(ids) = self.map.get(&key) {
            for &id in ids {
                if self.blobs[id].as_slice() == payload {
                    self.refs[id] += 1;
                    self.bytes_saved += payload.len() as u64;
                    return id;
                }
            }
        }
        let id = self.blobs.len();
        self.blobs.push(payload.to_vec());
        self.shapes.push((vocab, hidden));
        self.refs.push(1);
        self.map.entry(key).or_default().push(id);
        id
    }
    pub fn stored_bytes(&self) -> u64 {
        self.blobs.iter().map(|b| b.len() as u64).sum()
    }
    /// Same-shape groups with >1 distinct blob: the canonical-sharing
    /// *upper bound* if quality allowed one embedding per shape
    /// (measured: it does not — see doc). Returns bytes that would be
    /// saved by keeping only the largest-ref blob per shape.
    pub fn canonical_upper_bound_saved(&self) -> u64 {
        let mut by_shape: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (id, s) in self.shapes.iter().enumerate() {
            by_shape.entry(*s).or_default().push(id);
        }
        let mut saved = 0u64;
        for ids in by_shape.values() {
            if ids.len() > 1 {
                let keep = ids.iter().max_by_key(|&&id| self.refs[id]).unwrap();
                for &id in ids {
                    if id != *keep {
                        saved += self.blobs[id].len() as u64;
                    }
                }
            }
        }
        saved
    }
}

// ------------------------------------------------------- vocab pruning
/// Accounting for keeping `keep` of `vocab` embedding rows at `bpw`
/// (tied head counted once; pass `untied=true` for separate head).
/// Returns (bytes_before, bytes_after). Quality cost is coverage, not
/// bytes: measured keep-16k/49k covers 90.9% of English target tokens.
pub fn prune_accounting(
    vocab: usize,
    hidden: usize,
    keep: usize,
    bpw: f64,
    untied: bool,
) -> (u64, u64) {
    let mats = if untied { 2.0 } else { 1.0 };
    let before = (vocab as f64 * hidden as f64 * bpw / 8.0 * mats) as u64;
    let after = (keep.min(vocab) as f64 * hidden as f64 * bpw / 8.0 * mats) as u64;
    (before, after)
}

/// Fraction of a model's bytes saved by pruning, given the embedding
/// fraction of the model. Only worth it for embedding-dominated models
/// (Gemma-3-270M emb = 62.6% of params; a 7B tied model ~6.5%).
pub fn prune_model_saving(emb_fraction: f64, vocab: usize, keep: usize) -> f64 {
    emb_fraction * (1.0 - keep.min(vocab) as f64 / vocab as f64)
}

// --------------------------------------------------------- product VQ
/// Product quantizer: subvectors of dim `d`, codebook of `k` centroids
/// (shared across tensors/models — train once, amortize). Rate is
/// log2(k)/d bpw before index entropy coding. At 3 bpw: d=4,k=4096 or
/// d=2,k=64; residual VQ (below) uses d=8, 3 stages of k=256.
pub struct ProductQuantizer {
    pub d: usize,
    pub centroids: Vec<f32>,
} // [k*d]
impl ProductQuantizer {
    pub fn k(&self) -> usize {
        self.centroids.len() / self.d
    }
    pub fn bpw(&self) -> f64 {
        (self.k() as f64).log2() / self.d as f64
    }
    pub fn codebook_bytes_f16(&self) -> usize {
        self.centroids.len() * 2
    }
    /// Lloyd's algorithm on sample subvectors (rows of `sample`, len % d == 0).
    pub fn train(sample: &[f32], d: usize, k: usize, iters: usize, seed: u64) -> Self {
        let n = sample.len() / d;
        assert!(n >= k && d > 0);
        let mut s = seed | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut centroids = vec![0.0f32; k * d];
        for c in 0..k {
            let src = (rnd() % n as u64) as usize;
            centroids[c * d..(c + 1) * d].copy_from_slice(&sample[src * d..(src + 1) * d]);
        }
        let mut labels = vec![0usize; n];
        for _ in 0..iters {
            for i in 0..n {
                let x = &sample[i * d..(i + 1) * d];
                let (mut best, mut best_d) = (0usize, f32::INFINITY);
                for c in 0..k {
                    let dist: f32 = x
                        .iter()
                        .zip(&centroids[c * d..(c + 1) * d])
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    if dist < best_d {
                        best_d = dist;
                        best = c;
                    }
                }
                labels[i] = best;
            }
            let mut sums = vec![0.0f64; k * d];
            let mut counts = vec![0u64; k];
            for i in 0..n {
                counts[labels[i]] += 1;
                for j in 0..d {
                    sums[labels[i] * d + j] += sample[i * d + j] as f64;
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    for j in 0..d {
                        centroids[c * d + j] = (sums[c * d + j] / counts[c] as f64) as f32;
                    }
                } else {
                    let src = (rnd() % n as u64) as usize;
                    centroids[c * d..(c + 1) * d].copy_from_slice(&sample[src * d..(src + 1) * d]);
                }
            }
        }
        ProductQuantizer { d, centroids }
    }
    pub fn encode(&self, w: &[f32]) -> Vec<u32> {
        let n = w.len() / self.d;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = &w[i * self.d..(i + 1) * self.d];
            let (mut best, mut best_d) = (0u32, f32::INFINITY);
            for c in 0..self.k() {
                let dist: f32 = x
                    .iter()
                    .zip(&self.centroids[c * self.d..(c + 1) * self.d])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                if dist < best_d {
                    best_d = dist;
                    best = c as u32;
                }
            }
            out.push(best);
        }
        out
    }
    pub fn decode(&self, codes: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(codes.len() * self.d);
        for &c in codes {
            out.extend_from_slice(&self.centroids[c as usize * self.d..(c as usize + 1) * self.d]);
        }
        out
    }
    /// Empirical index entropy (bits/code) — effective bpw after
    /// entropy-coding indices is this divided by d.
    pub fn index_entropy_bits(codes: &[u32], k: usize) -> f64 {
        let mut counts = vec![0u64; k];
        for &c in codes {
            counts[c as usize] += 1;
        }
        let n = codes.len() as f64;
        counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / n;
                -p * p.log2()
            })
            .sum()
    }
}

/// Residual VQ: sum of per-stage codebooks. d=8, 3x k=256 = 3 bpw.
pub struct ResidualQuantizer {
    pub stages: Vec<ProductQuantizer>,
}
impl ResidualQuantizer {
    pub fn train(sample: &[f32], d: usize, stage_ks: &[usize], iters: usize, seed: u64) -> Self {
        let mut resid = sample.to_vec();
        let mut stages = Vec::new();
        for (i, &k) in stage_ks.iter().enumerate() {
            let pq = ProductQuantizer::train(&resid, d, k, iters, seed + i as u64 * 7919);
            let rec = pq.decode(&pq.encode(&resid));
            for (r, x) in resid.iter_mut().zip(&rec) {
                *r -= x;
            }
            stages.push(pq);
        }
        ResidualQuantizer { stages }
    }
    pub fn bpw(&self) -> f64 {
        self.stages.iter().map(|s| s.bpw()).sum()
    }
    pub fn encode(&self, w: &[f32]) -> Vec<Vec<u32>> {
        let mut resid = w.to_vec();
        let mut out = Vec::new();
        for pq in &self.stages {
            let codes = pq.encode(&resid);
            let rec = pq.decode(&codes);
            for (r, x) in resid.iter_mut().zip(&rec) {
                *r -= x;
            }
            out.push(codes);
        }
        out
    }
    pub fn decode(&self, codes: &[Vec<u32>]) -> Vec<f32> {
        let mut out = vec![0.0f32; codes[0].len() * self.stages[0].d];
        for (pq, c) in self.stages.iter().zip(codes) {
            for (o, x) in out.iter_mut().zip(pq.decode(c)) {
                *o += x;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pseudo_payload(blocks: usize) -> Vec<u8> {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut out = Vec::with_capacity(blocks * 6);
        for _ in 0..blocks {
            let cand = (rnd() % 256) as u8;
            out.push(cand);
            // scale correlated with candidate (measured structure)
            out.push(80 + (cand % 32) + (rnd() % 8) as u8);
            let mut prev = 8u8;
            for _ in 0..4 {
                let lo = (prev + (rnd() % 5) as u8).saturating_sub(2).min(15);
                let hi = (lo + (rnd() % 5) as u8).saturating_sub(2).min(15);
                out.push(lo | (hi << 4));
                prev = hi;
            }
        }
        out
    }
    #[test]
    fn context_payload_roundtrip_and_shrinks() {
        let payload = pseudo_payload(50_000);
        let blob = context_compress_payload(&payload);
        assert!(
            blob.len() < payload.len(),
            "{} !< {}",
            blob.len(),
            payload.len()
        );
        assert_eq!(context_decompress_payload(&blob, 50_000).unwrap(), payload);
        assert!(context_decompress_payload(&[1, 2], 10).is_err());
    }
    #[test]
    fn embedding_store_dedup_and_bound() {
        let mut store = EmbeddingStore::new();
        let a = vec![7u8; 1000];
        let b = vec![9u8; 1000];
        let id1 = store.intern(49152, 576, &a);
        let id2 = store.intern(49152, 576, &a);
        let id3 = store.intern(49152, 576, &b);
        assert_eq!(id1, id2);
        assert_ne!(id1, id3);
        assert_eq!(store.bytes_saved, 1000);
        assert_eq!(store.stored_bytes(), 2000);
        // canonical upper bound: drop one of the two same-shape blobs
        assert_eq!(store.canonical_upper_bound_saved(), 1000);
    }
    #[test]
    fn prune_math() {
        let (before, after) = prune_accounting(262144, 640, 32768, 3.0, false);
        assert!(after * 8 <= before + 8);
        // Gemma-3-270M: emb 62.6%, keep 32k/262k saves ~55% of model
        let s = prune_model_saving(0.626, 262144, 32768);
        assert!((s - 0.548).abs() < 0.01, "{s}");
        // 7B tied: emb ~6.5%, keep 32k/128k saves ~4.9%
        let s2 = prune_model_saving(0.065, 128256, 32768);
        assert!((s2 - 0.048).abs() < 0.01, "{s2}");
    }
    fn sample_weights(n: usize) -> Vec<f32> {
        // correlated subvectors: shared per-group factor + noise
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 10000) as f32 / 10000.0 - 0.5
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let g = rnd() * 0.08;
            for _ in 0..8 {
                out.push(g + rnd() * 0.02);
            }
        }
        out.truncate(n);
        out
    }
    fn mse(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y) as f64 * (*x - *y) as f64)
            .sum::<f64>()
            / a.len() as f64
    }
    #[test]
    fn pq_and_rvq_roundtrip_rate() {
        let w = sample_weights(16 * 1024);
        let pq = ProductQuantizer::train(&w, 4, 256, 8, 42);
        assert!((pq.bpw() - 2.0).abs() < 1e-9);
        let codes = pq.encode(&w);
        let rec = pq.decode(&codes);
        assert_eq!(rec.len(), w.len());
        assert!(mse(&w, &rec) < mse(&w, &vec![0.0; w.len()]) * 0.2);
        let ent = ProductQuantizer::index_entropy_bits(&codes, 256);
        assert!(ent <= 8.0 && ent > 4.0, "entropy {ent}");
        let rvq = ResidualQuantizer::train(&w, 8, &[256, 256, 256], 6, 7);
        assert!((rvq.bpw() - 3.0).abs() < 1e-9);
        let rec2 = rvq.decode(&rvq.encode(&w));
        assert!(
            mse(&w, &rec2) < mse(&w, &rec),
            "rvq 3bpw should beat pq 2bpw"
        );
    }
}
