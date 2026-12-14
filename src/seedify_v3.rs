//! Seedify format v3 prototype: lossless stacking at 3bpw quality.
//!
//! Measured on the seedified library (2026-12-11): a v2 block is 48 bits
//! (8b candidate + 8b scale code + 8x4b coefficients) with symbol entropies
//! candidate 7.98b, scale 5.19b, coefficients 3.81b each = 43.7b ideal.
//! v3 therefore stores payloads as transposed symbol streams (candidate,
//! scale, one stream per coefficient position) range-coded with adaptive
//! order-0 models: ~9-10% smaller, bit-exact reconstruction, same cosine.
//! On top: tensor/chunk dedup index (content-addressed blobs shared across
//! the library) and fork delta blobs (XOR vs base payload, range-coded;
//! only worthwhile for true forks sharing a base — measured XOR factor
//! 0.84 for LFM2 vs LFM2-VL, ~0.99 for retrained generations).
//!
//! This module is standalone (no crate deps) so it can be tested with
//! `rustc --test src/seedify_v3.rs` and wired into lib.rs/seedify.rs once
//! parallel work lands. v2 files remain readable by seedify.rs unchanged;
//! v3 is a container around v2 payloads, not a re-seedification.

use std::collections::HashMap;

// ------------------------------------------------------------ range coder
/// Adaptive order-0 range coder over byte/nibble symbols (alphabet <= 256).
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
        let range = (self.high as u64 - self.low as u64 + 1) as u64;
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

/// Adaptive frequency model shared by encoder/decoder (must stay in sync).
pub struct AdaptiveModel {
    pub freq: Vec<u32>,
    pub total: u32,
}
impl AdaptiveModel {
    pub fn new(alphabet: usize) -> Self {
        AdaptiveModel {
            freq: vec![1; alphabet],
            total: alphabet as u32,
        }
    }
    fn cum(&self, sym: usize) -> u32 {
        self.freq[..sym].iter().sum()
    }
    fn bump(&mut self, sym: usize) {
        self.freq[sym] += 16;
        self.total += 16;
        if self.total > 1 << 14 {
            self.total = 0;
            for f in &mut self.freq {
                *f = (*f + 1) >> 1;
                self.total += *f;
            }
        }
    }
    pub fn encode_sym(&mut self, enc: &mut RangeEncoder, sym: usize) {
        enc.encode(self.cum(sym), self.freq[sym], self.total);
        self.bump(sym);
    }
    pub fn decode_sym(&mut self, dec: &mut RangeDecoder) -> usize {
        let cum = dec.decode_cum(self.total);
        let mut acc = 0u32;
        let mut sym = 0usize;
        while acc + self.freq[sym] <= cum {
            acc += self.freq[sym];
            sym += 1;
        }
        dec.update(acc, self.freq[sym], self.total);
        self.bump(sym);
        sym
    }
}

pub fn entropy_encode(symbols: &[u8], alphabet: usize) -> Vec<u8> {
    let mut model = AdaptiveModel::new(alphabet);
    let mut enc = RangeEncoder::new();
    for &s in symbols {
        model.encode_sym(&mut enc, s as usize);
    }
    enc.finish()
}
pub fn entropy_decode(data: &[u8], alphabet: usize, count: usize) -> Vec<u8> {
    let mut model = AdaptiveModel::new(alphabet);
    let mut dec = RangeDecoder::new(data);
    (0..count)
        .map(|_| model.decode_sym(&mut dec) as u8)
        .collect()
}

// ------------------------------------------------- v2 payload transpose
/// v2 block = 6 bytes: [candidate, scale, coeff bytes x4 (8 nibbles)].
/// Transpose into 10 symbol streams for entropy coding.
pub fn transpose_payload(payload: &[u8]) -> Vec<Vec<u8>> {
    let blocks = payload.len() / 6;
    let mut streams: Vec<Vec<u8>> = (0..10).map(|_| Vec::with_capacity(blocks)).collect();
    for b in 0..blocks {
        let p = &payload[b * 6..b * 6 + 6];
        streams[0].push(p[0]);
        streams[1].push(p[1]);
        for j in 0..4 {
            streams[2 + 2 * j].push(p[2 + j] & 15);
            streams[3 + 2 * j].push(p[2 + j] >> 4);
        }
    }
    streams
}
pub fn untranspose_payload(streams: &[Vec<u8>]) -> Vec<u8> {
    let blocks = streams[0].len();
    let mut out = vec![0u8; blocks * 6];
    for b in 0..blocks {
        out[b * 6] = streams[0][b];
        out[b * 6 + 1] = streams[1][b];
        for j in 0..4 {
            out[b * 6 + 2 + j] = streams[2 + 2 * j][b] | (streams[3 + 2 * j][b] << 4);
        }
    }
    out
}
const STREAM_ALPHABETS: [usize; 10] = [256, 256, 16, 16, 16, 16, 16, 16, 16, 16];

/// Losslessly compress one v2 tensor payload. Returns (blob, original_len).
/// Blob: 10 x (u32 coded_len) + coded streams.
pub fn compress_payload(payload: &[u8]) -> Vec<u8> {
    let streams = transpose_payload(payload);
    let mut out = Vec::new();
    for (i, s) in streams.iter().enumerate() {
        let coded = entropy_encode(s, STREAM_ALPHABETS[i]);
        out.extend_from_slice(&(coded.len() as u32).to_le_bytes());
        out.extend_from_slice(&coded);
    }
    out
}
pub fn decompress_payload(blob: &[u8], blocks: usize) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let mut streams = Vec::new();
    for i in 0..10 {
        if pos + 4 > blob.len() {
            return Err("v3: truncated stream header".into());
        }
        let len = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > blob.len() {
            return Err("v3: truncated stream".into());
        }
        streams.push(entropy_decode(
            &blob[pos..pos + len],
            STREAM_ALPHABETS[i],
            blocks,
        ));
        pos += len;
    }
    Ok(untranspose_payload(&streams))
}

// ------------------------------------------------------------ dedup index
/// Content-addressed blob store: identical tensors/chunks across the whole
/// library are stored once. FNV-1a key + byte verification on collision.
pub struct DedupIndex {
    pub blobs: Vec<Vec<u8>>,
    map: HashMap<u64, Vec<usize>>,
    pub bytes_saved: u64,
}
fn fnv1a(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
impl DedupIndex {
    pub fn new() -> Self {
        DedupIndex {
            blobs: Vec::new(),
            map: HashMap::new(),
            bytes_saved: 0,
        }
    }
    /// Intern a blob; returns its id. Duplicate content reuses the id.
    pub fn intern(&mut self, blob: &[u8]) -> usize {
        let h = fnv1a(blob);
        if let Some(ids) = self.map.get(&h) {
            for &id in ids {
                if self.blobs[id].as_slice() == blob {
                    self.bytes_saved += blob.len() as u64;
                    return id;
                }
            }
        }
        let id = self.blobs.len();
        self.blobs.push(blob.to_vec());
        self.map.entry(h).or_default().push(id);
        id
    }
    pub fn stored_bytes(&self) -> u64 {
        self.blobs.iter().map(|b| b.len() as u64).sum()
    }
}

/// Chunk-level dedup: split payload into fixed chunks, intern each.
/// Returns chunk ids; reconstruction concatenates blobs (last chunk may be
/// short — caller records original length).
pub fn chunk_intern(index: &mut DedupIndex, payload: &[u8], chunk: usize) -> Vec<usize> {
    payload
        .chunks(chunk.max(1))
        .map(|c| index.intern(c))
        .collect()
}
pub fn chunk_reconstruct(index: &DedupIndex, ids: &[usize], orig_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(orig_len);
    for &id in ids {
        out.extend_from_slice(&index.blobs[id]);
    }
    out.truncate(orig_len);
    out
}

// ------------------------------------------------------------ fork deltas
/// Delta blob for a fork payload vs its base: XOR + entropy coding.
/// Worthwhile only when the fork truly shares the base (measured 0.84x for
/// LFM2->LFM2-VL; ~0.99x for retrained generations — check before use).
pub fn delta_encode(base: &[u8], fork: &[u8]) -> Vec<u8> {
    assert_eq!(base.len(), fork.len());
    let xor: Vec<u8> = base.iter().zip(fork).map(|(a, b)| a ^ b).collect();
    entropy_encode(&xor, 256)
}
pub fn delta_decode(base: &[u8], blob: &[u8]) -> Vec<u8> {
    let xor = entropy_decode(blob, 256, base.len());
    base.iter().zip(xor).map(|(a, b)| a ^ b).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pseudo_payload(blocks: usize) -> Vec<u8> {
        // Mimic measured distributions: candidate ~uniform, scale concentrated,
        // coefficients center-heavy.
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut out = Vec::with_capacity(blocks * 6);
        for _ in 0..blocks {
            out.push((rnd() % 256) as u8);
            out.push(90 + (rnd() % 40) as u8);
            for _ in 0..4 {
                let lo = ((rnd() % 7) + (rnd() % 7)) as u8; // 0..12 center-heavy
                let hi = ((rnd() % 7) + (rnd() % 7)) as u8;
                out.push(lo | (hi << 4));
            }
        }
        out
    }
    #[test]
    fn payload_roundtrip_and_shrinks() {
        let payload = pseudo_payload(50_000);
        let blob = compress_payload(&payload);
        assert!(
            blob.len() < payload.len(),
            "{} !< {}",
            blob.len(),
            payload.len()
        );
        let back = decompress_payload(&blob, 50_000).unwrap();
        assert_eq!(back, payload);
    }
    #[test]
    fn dedup_and_chunk_roundtrip() {
        let mut idx = DedupIndex::new();
        let a = pseudo_payload(1_000);
        let id1 = idx.intern(&a);
        let id2 = idx.intern(&a);
        assert_eq!(id1, id2);
        assert_eq!(idx.bytes_saved, a.len() as u64);
        let ids = chunk_intern(&mut idx, &a, 1024);
        assert_eq!(chunk_reconstruct(&idx, &ids, a.len()), a);
    }
    #[test]
    fn delta_roundtrip() {
        let base = pseudo_payload(5_000);
        let mut fork = base.clone();
        for i in (0..fork.len()).step_by(97) {
            fork[i] ^= 0x55;
        }
        let blob = delta_encode(&base, &fork);
        assert!(blob.len() < fork.len());
        assert_eq!(delta_decode(&base, &blob), fork);
    }
    #[test]
    fn entropy_roundtrip_edge() {
        for syms in [vec![], vec![0u8], vec![15u8; 1000]] {
            let coded = entropy_encode(&syms, 16);
            assert_eq!(entropy_decode(&coded, 16, syms.len()), syms);
        }
    }
}
