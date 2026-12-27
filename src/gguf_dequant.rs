//! GGUF lower-quant dequantizers for model loading and inspection.
//! These support Q6/Q4-class GGUF tensors as well as higher-precision
//! formats, reducing memory and enabling broader local-model support.
//!
//! Layouts/formulas follow ggml's `dequantize_row_*` (llama.cpp
//! ggml-quants.c / ggml-common.h block structs). Supported tensor
//! types: Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9,
//! Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15, IQ4_NL=20, IQ4_XS=23.
//! Q4 is the minimum source quant (Stanley 2026-12-12: no Q3/Q2
//! source support, Q4 minimum is more reliable). Anything else
//! fails closed in the caller — never silently mis-decoded.
//! (Native binary/ternary types live in `native_lowbit`; IQ1/IQ2/IQ3
//! grid types are below the Q4 floor and not decoded here, see
//! docs/gguf-lower-quant.md.)
//!
//! Mixed-quant files (Q4_K_M, Q5_K_M, ...) are just per-tensor
//! types from this set, so they work as long as every tensor type is
//! in the table.

use crate::model_file::f16_to_f32;

/// (gguf type id, name, elements per block, bytes per block)
pub const GGUF_QUANT_TYPES: &[(u32, &str, usize, usize)] = &[
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (20, "IQ4_NL", 32, 18),
    (23, "IQ4_XS", 256, 136),
];

pub fn quant_type(ty: u32) -> Option<(&'static str, usize, usize)> {
    GGUF_QUANT_TYPES
        .iter()
        .find(|t| t.0 == ty)
        .map(|t| (t.1, t.2, t.3))
}
pub fn is_supported_quant(ty: u32) -> bool {
    quant_type(ty).is_some()
}
/// Nominal bits/weight of the source type (block bytes only).
pub fn nominal_bpw(ty: u32) -> Option<f64> {
    quant_type(ty).map(|(_, elems, bytes)| bytes as f64 * 8.0 / elems as f64)
}
/// Exact stored bytes for `numel` weights; numel must be a whole
/// number of blocks (ggml requires row length % block == 0, so any
/// real tensor satisfies this).
pub fn byte_len(ty: u32, numel: usize) -> Result<u64, String> {
    let (name, elems, bytes) =
        quant_type(ty).ok_or_else(|| format!("gguf: unsupported quant type {ty}"))?;
    if numel % elems != 0 {
        return Err(format!(
            "gguf: {name} tensor numel {numel} not multiple of block {elems}"
        ));
    }
    Ok((numel / elems * bytes) as u64)
}
/// Byte offset of element `start` (start must be block-aligned;
/// streaming callers chunk at >=256 weights).
pub fn byte_offset(ty: u32, start: usize) -> Result<u64, String> {
    byte_len(ty, start)
}

fn f16(raw: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()))
}

const KVALUES_IQ4NL: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize `numel` weights of GGUF type `ty` from `raw` into `out`
/// (out.len() == numel, raw.len() >= byte_len(ty, numel)).
pub fn dequant(ty: u32, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let (name, elems, bytes) =
        quant_type(ty).ok_or_else(|| format!("gguf: unsupported quant type {ty}"))?;
    let numel = out.len();
    if numel % elems != 0 {
        return Err(format!(
            "gguf: {name} numel {numel} not multiple of block {elems}"
        ));
    }
    let need = numel / elems * bytes;
    if raw.len() < need {
        return Err(format!(
            "gguf: {name} raw {} bytes < needed {need}",
            raw.len()
        ));
    }
    for (bi, blk) in raw[..need].chunks_exact(bytes).enumerate() {
        dequant_block(ty, blk, &mut out[bi * elems..(bi + 1) * elems]);
    }
    Ok(())
}

fn dequant_block(ty: u32, b: &[u8], y: &mut [f32]) {
    match ty {
        2 => {
            // Q4_0: d, qs[16]
            let d = f16(b, 0);
            for j in 0..16 {
                y[j] = d * ((b[2 + j] & 0xF) as i32 - 8) as f32;
                y[j + 16] = d * ((b[2 + j] >> 4) as i32 - 8) as f32;
            }
        }
        3 => {
            // Q4_1: d, m, qs[16]
            let (d, m) = (f16(b, 0), f16(b, 2));
            for j in 0..16 {
                y[j] = d * (b[4 + j] & 0xF) as f32 + m;
                y[j + 16] = d * (b[4 + j] >> 4) as f32 + m;
            }
        }
        6 | 7 => {
            // Q5_0: d, qh u32, qs[16]; Q5_1: d, m, qh, qs
            let (d, m, qh_off) = if ty == 6 {
                (f16(b, 0), 0.0, 2)
            } else {
                (f16(b, 0), f16(b, 2), 4)
            };
            let qh = u32::from_le_bytes(b[qh_off..qh_off + 4].try_into().unwrap());
            let qs = &b[qh_off + 4..qh_off + 20];
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as i32;
                let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                if ty == 6 {
                    y[j] = d * (((qs[j] & 0xF) as i32 | xh0) - 16) as f32;
                    y[j + 16] = d * (((qs[j] >> 4) as i32 | xh1) - 16) as f32;
                } else {
                    y[j] = d * ((qs[j] & 0xF) as i32 | xh0) as f32 + m;
                    y[j + 16] = d * ((qs[j] >> 4) as i32 | xh1) as f32 + m;
                }
            }
        }
        8 | 9 => {
            // Q8_0: d, qs[32] i8; Q8_1: d, s, qs[32] (s unused)
            let (d, off) = if ty == 8 {
                (f16(b, 0), 2)
            } else {
                (f16(b, 0), 4)
            };
            for j in 0..32 {
                y[j] = d * b[off + j] as i8 as f32;
            }
        }
        12 | 13 => {
            // Q4_K: d,dmin,scales[12],qs[128]
            // Q5_K: d,dmin,scales[12],qh[32],qs[128]
            let (d, dmin) = (f16(b, 0), f16(b, 2));
            let scales = &b[4..16];
            let (qh, qs) = if ty == 12 {
                (&[][..], &b[16..144])
            } else {
                (&b[16..48], &b[48..176])
            };
            let mut is = 0usize;
            let mut yy = 0usize;
            let (mut u1, mut u2) = (1u8, 2u8);
            for grp in 0..4 {
                let q = &qs[grp * 32..grp * 32 + 32];
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (d1, mm1) = (d * sc1 as f32, dmin * m1 as f32);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let (d2, mm2) = (d * sc2 as f32, dmin * m2 as f32);
                is += 2;
                for l in 0..32 {
                    let hi = if ty == 13 && qh[l] & u1 != 0 { 16 } else { 0 };
                    y[yy + l] = d1 * ((q[l] & 0xF) as i32 + hi) as f32 - mm1;
                }
                for l in 0..32 {
                    let hi = if ty == 13 && qh[l] & u2 != 0 { 16 } else { 0 };
                    y[yy + 32 + l] = d2 * ((q[l] >> 4) as i32 + hi) as f32 - mm2;
                }
                yy += 64;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        14 => {
            // Q6_K: ql[128], qh[64], scales[16] i8, d
            let d = f16(b, 208);
            let scales = &b[192..208];
            for half in 0..2 {
                let ql = &b[half * 64..half * 64 + 64];
                let qh = &b[128 + half * 32..128 + half * 32 + 32];
                let sc = &scales[half * 8..half * 8 + 8];
                let yy = half * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    y[yy + l] = d * sc[is] as i8 as f32 * q1 as f32;
                    y[yy + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                    y[yy + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                    y[yy + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
        15 => {
            // Q8_K: d f32, qs[256] i8, bsums[16] i16 (unused)
            let d = f32::from_le_bytes(b[0..4].try_into().unwrap());
            for j in 0..256 {
                y[j] = d * b[4 + j] as i8 as f32;
            }
        }
        20 => {
            // IQ4_NL: d, qs[16]
            let d = f16(b, 0);
            for j in 0..16 {
                y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
            }
        }
        23 => {
            // IQ4_XS: d, scales_h u16, scales_l[4], qs[128]
            let d = f16(b, 0);
            let scales_h = u16::from_le_bytes(b[2..4].try_into().unwrap());
            let scales_l = &b[4..8];
            let qs = &b[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                    | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                let dl = d * (ls - 32) as f32;
                let q = &qs[ib * 16..ib * 16 + 16];
                for j in 0..16 {
                    y[ib * 32 + j] = dl * KVALUES_IQ4NL[(q[j] & 0xF) as usize] as f32;
                    y[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                }
            }
        }
        _ => unreachable!("quant_type gate"),
    }
}

/// Minimum recommended GGUF source quant per library tier, from the
/// double-quant measurement in docs/gguf-lower-quant.md. Returns
/// (file-suffix label, rationale). Native binary/ternary models are
/// seeded at native bpw and never pass through here.
pub fn min_source_quant(tier: &str) -> (&'static str, &'static str) {
    match tier {
        "flagship" => (
            "Q5_K_M",
            "Q4_K_M is the hard minimum (Stanley 2026-12-12); measured \
             flagship-from-Q4_K_M cosine/PPL/generation stayed in the \
             Q5/Q6/Q8 band at 135M, Q5_K_M preferred when storage \
             allows, Q6_K when it is cheap",
        ),
        "archive" => (
            "Q4_K_M",
            "archive seed 3bpw reconstruction error dominates Q4_K_M \
             source error (cosine vs f16 0.9255 vs 0.9264 from f16); \
             sub-Q4 sources are not supported at all",
        ),
        _ => ("Q4_K_M", "unknown tier: Q4 hard minimum"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_file::f32_to_f16;

    fn blk(ty: u32) -> Vec<u8> {
        let (_, _, bytes) = quant_type(ty).unwrap();
        vec![0u8; bytes]
    }
    fn put_f16(b: &mut [u8], off: usize, v: f32) {
        b[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    fn dec(ty: u32, b: &[u8]) -> Vec<f32> {
        let (_, elems, _) = quant_type(ty).unwrap();
        let mut y = vec![0.0; elems];
        dequant(ty, b, &mut y).unwrap();
        y
    }

    #[test]
    fn table_and_sizes() {
        assert_eq!(byte_len(12, 256).unwrap(), 144);
        assert_eq!(byte_len(14, 512).unwrap(), 420);
        assert!((nominal_bpw(14).unwrap() - 6.5625).abs() < 1e-9);
        assert!((nominal_bpw(12).unwrap() - 4.5).abs() < 1e-9);
        assert!(byte_len(12, 100).is_err());
        assert!(dequant(99, &[0; 64], &mut [0.0; 32]).is_err());
        assert!(dequant(2, &[0; 4], &mut [0.0; 32]).is_err());
    }

    #[test]
    fn legacy_vectors() {
        // Q4_0 d=0.5, qs[0]=0x98 -> y0=(8-8)*.5=0, y16=(9-8)*.5=.5
        let mut b = blk(2);
        put_f16(&mut b, 0, 0.5);
        b[2] = 0x98;
        let y = dec(2, &b);
        assert_eq!((y[0], y[16]), (0.0, 0.5));
        // Q4_1 d=0.25 m=1, qs[0]=0x21 -> y0=1.25, y16=1.5
        let mut b = blk(3);
        put_f16(&mut b, 0, 0.25);
        put_f16(&mut b, 2, 1.0);
        b[4] = 0x21;
        let y = dec(3, &b);
        assert_eq!((y[0], y[16]), (1.25, 1.5));
        // Q5_0 d=1, qh bit0 + bit16 set, qs[0]=0 -> y0=16-16=0, y16=0
        let mut b = blk(6);
        put_f16(&mut b, 0, 1.0);
        b[2..6].copy_from_slice(&((1u32) | (1u32 << 16)).to_le_bytes());
        let y = dec(6, &b);
        assert_eq!((y[0], y[16], y[1]), (0.0, 0.0, -16.0));
        // Q8_1 d=2, qs[0]=-3 -> -6 (s ignored)
        let mut b = blk(9);
        put_f16(&mut b, 0, 2.0);
        b[4] = (-3i8) as u8;
        assert_eq!(dec(9, &b)[0], -6.0);
        // IQ4_NL d=0.01 qs[0]=0xF7 -> y0=-10*.01, y16=113*.01
        let mut b = blk(20);
        put_f16(&mut b, 0, 0.01);
        b[2] = 0xF7;
        let y = dec(20, &b);
        assert!((y[0] + 0.1).abs() < 1e-3 && (y[16] - 1.13).abs() < 1e-3);
    }

    #[test]
    fn kquant_vectors() {
        // Q4_K: d=1,dmin=0, scales all zero except sc for subblock0 =2
        // (scales[0]=2), qs[0]=0x53 -> y0=2*3=6, y32 uses subblock1 sc=0 -> 0
        let mut b = blk(12);
        put_f16(&mut b, 0, 1.0);
        b[4] = 2;
        b[16] = 0x53;
        let y = dec(12, &b);
        assert_eq!((y[0], y[32]), (6.0, 0.0));
        // get_scale_min_k4 high subblocks: scales[8]=0x21, scales[0]=0xC0
        // j=4: sc=(0x21&0xF)|((0xC0>>6)<<4)=1|48=49; m=(0x21>>4)|((scales[4]>>6)<<4)=2
        let mut s = [0u8; 12];
        s[8] = 0x21;
        s[0] = 0xC0;
        assert_eq!(get_scale_min_k4(4, &s), (49, 2));
        // Q5_K: qh[0] bit0 set adds 16 to y0
        let mut b = blk(13);
        put_f16(&mut b, 0, 1.0);
        b[4] = 1;
        b[16] = 1;
        b[48] = 0x03;
        assert_eq!(dec(13, &b)[0], 19.0);
        // Q6_K: d=0.5, scales[0]=2, ql[0]=0x21, qh[0]=0b11100100
        // q1=(1|0)-32=-31 -> y0=.5*2*-31=-31; q3=(2|48)-32=18, sc[4]=0 -> 0
        let mut b = blk(14);
        put_f16(&mut b, 208, 0.5);
        b[192] = 2;
        b[0] = 0x21;
        b[128] = 0b1110_0100;
        let y = dec(14, &b);
        assert_eq!(y[0], -31.0);
        // q2 uses ql[32]=0, qh bits2-3 = 01 -> (0|16)-32=-16, sc[2]=0 -> 0
        assert_eq!(y[32], 0.0);
        // Q8_K: d=0.25 f32, qs[0]=8 -> 2
        let mut b = blk(15);
        b[0..4].copy_from_slice(&0.25f32.to_le_bytes());
        b[4] = 8;
        assert_eq!(dec(15, &b)[0], 2.0);
        // IQ4_XS: d=1, scales_l[0]=0x2? ls for ib0 = (scales_l[0]&0xF)=34? no:
        // ls = low nibble | scales_h bits<<4; set scales_h=2 (bits0-1=2 -> 32),
        // scales_l[0]=0 -> ls=32 -> dl=0. Set scales_h=2, scales_l[0]=1 -> ls=33, dl=1
        let mut b = blk(23);
        put_f16(&mut b, 0, 1.0);
        b[2..4].copy_from_slice(&2u16.to_le_bytes());
        b[4] = 1;
        b[8] = 0xF7;
        let y = dec(23, &b);
        assert_eq!((y[0], y[16]), (-10.0, 113.0));
    }

    #[test]
    fn policy() {
        assert_eq!(min_source_quant("flagship").0, "Q5_K_M");
        assert!(!is_supported_quant(10) && !is_supported_quant(11)); // Q2_K/Q3_K below Q4 floor
        assert_eq!(min_source_quant("archive").0, "Q4_K_M");
    }
}
