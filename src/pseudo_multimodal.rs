//! Pseudo-AI multimodal tier (Stanley, 2026-12-19): deterministic,
//! model-free image / audio / video / document understanding that
//! answers *before* generated AI, same fail-upward contract as
//! `pseudo_more_media.rs` / `pseudo_sweep_nlp.rs` — explicit payload
//! shapes only, `None` declines and the cascade escalates.
//!
//! Audit of what already existed (2026-12-19, before this module):
//!   * `pseudo_more_media`: Sobel/template-match over grayscale
//!     *matrix text* payloads, spectral-peak audio fingerprint over
//!     sample-list payloads, CSV cleaning, chart *generation*,
//!     physics. No real file/byte decoding, no OCR.
//!   * `pseudo_sweep_nlp` media parts: image histogram / dominant
//!     color / aHash over pixel-list payloads; pitch (autocorr),
//!     VAD and tempo over sample-list payloads. No WAV/image bytes.
//!   * `core_multimodal` + `multimodal` + `image_input` +
//!     `media_input`: encoder-free projection of image patches /
//!     16 kHz audio chunks / sampled video frames (FFmpeg decode,
//!     PNG/JPEG/BMP via the `image` crate) into Chimera state with
//!     a seeded ternary basis. Untrained conditioning only — the
//!     GUI itself states it is "not OCR, transcription, captioning,
//!     or demonstrated semantic understanding".
//!   * API/GUI: OpenAI-style `data:image/...;base64` and
//!     `input_audio` base64 WAV parts feed the projection above;
//!     no pseudo-tier media answers were reachable from them.
//! This module fills the pseudo-tier gap: real byte-level decoding
//! (PGM/PPM/BMP here; PNG/JPEG/BMP via `image_input`; WAV PCM16/
//! float32 via `core_multimodal`, PCM8/24/32 fallback here) plus
//! classical analysis. It reuses those decoders instead of
//! duplicating them.
//!
//! Brain bottleneck: `answer()` returns the same
//! (text, confidence, mechanism) shape as the other pseudo modules
//! so the cascade can return it as `Tier::Pseudo`, which routes it
//! through symbolic2 conditioning + `pseudo_brain::finalize_answer`
//! in `Cascade::ask` like every other pseudo answer. Wiring it
//! into cascade.rs/api.rs is the parent's edit; this module only
//! registers in lib.rs.
//!
//! GPU: the one genuinely dense op — OCR glyph-template scoring
//! (charset x 35 template matrix times a 35-vector per glyph) —
//! dispatches through `gpu_pseudo::matvec_act` (CPU reference +
//! wgpu kernel + fallback, shared device selection). Everything
//! else is branchy/serial classical CV/DSP where dispatch overhead
//! would dominate; those stay CPU and say so.
//!
//! Honest limits: there is NO vision model, NO real OCR engine and
//! NO ASR here. OCR-lite is 5x7 template matching over segmented
//! glyphs: clean rendered/printed uppercase+digits+punctuation
//! works, handwriting / proportional serif / scene text will not.
//! Captions are statistical scaffolds (color/brightness/texture),
//! not semantic descriptions. Audio "transcript" output is VAD
//! segments with pitch/energy hooks for a future ASR, explicitly
//! labelled not-a-transcript. Confidence reflects that: exact
//! statistics ~0.98, OCR scaled by template-match quality,
//! scaffolds ~0.82-0.88 (above the cascade's 0.8 pseudo floor
//! only because the *statistics* are exact, not the semantics).

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct MultimodalAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &[
    "image-stats",
    "image-caption-scaffold",
    "ocr-lite",
    "audio-analysis",
    "video-analysis",
    "table-qa",
    "chart-extract",
    "document-qa",
];

const MAX_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;
const MAX_IMAGE_PIXELS: usize = 4_000_000;
const MAX_IMAGE_SIDE: usize = 4096;
const MAX_AUDIO_SAMPLES: usize = 48_000 * 120;
const MAX_FRAMES: usize = 64;
/// Aggregate video budgets. Per-frame caps alone amplify: 64 frames
/// at the 8 MiB payload / 4 Mpixel image caps would retain ~512 MiB
/// of encoded payload and ~768 MiB of decoded RGB. The whole
/// sequence is therefore capped before any frame is decoded
/// (encoded total) and while decoding (pixel total), and frames
/// are reduced to a 32x32 grid + stats and dropped one at a time.
const MAX_VIDEO_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_VIDEO_TOTAL_PIXELS: usize = 8_000_000;
const MAX_TABLE_ROWS: usize = 5_000;
const MAX_TABLE_COLS: usize = 64;

/// Resident bytes: the 5x7 glyph template table + mechanism names +
/// code-size estimate in the style of pseudo_more_media.rs.
pub fn resident_bytes() -> usize {
    8192 + GLYPHS.len() * 7 * 6 + MECHANISMS.iter().map(|m| m.len() + 16).sum::<usize>()
}

fn ans(text: String, confidence: f32, mechanism: &'static str) -> Option<MultimodalAnswer> {
    Some(MultimodalAnswer {
        text,
        confidence: confidence.clamp(0.0, 1.0),
        mechanism,
    })
}

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// Case-insensitive prefix match; returns payload from the original.
fn strip_prefix<'a>(q: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    let lower = q.to_lowercase();
    for p in prefixes {
        if lower.starts_with(p) {
            return Some(q[p.len()..].trim());
        }
    }
    None
}

// ================= payload decoding =================

/// Payload conventions, matching the API surface: raw base64,
/// `data:<mime>;base64,...` URLs, or an explicit `file:<path>`
/// restricted to media/document extensions and the byte cap (the
/// same trust level as the GUI file picker; arbitrary-file reads
/// are refused by extension).
pub fn decode_payload(payload: &str) -> Option<Vec<u8>> {
    let p = payload.trim();
    if strip_prefix(p, &["file:"]).is_some() {
        // SECURITY: prompt text is remote-input reachable (API chat);
        // file: payloads would be arbitrary local-file read. Attachments
        // go through the GUI picker / media parts, never prompt text.
        return None;
    }
    let b64 = if p.to_lowercase().starts_with("data:") {
        p.split_once(";base64,")?.1
    } else {
        p
    };
    let b64 = b64.trim();
    // Reject before decoding: base64 expands ~4:3, so an encoded
    // payload longer than the decoded cap can never be accepted;
    // decoding it first would allocate the full oversize buffer.
    if b64.len() > MAX_PAYLOAD_BYTES / 3 * 4 + 4 {
        return None;
    }
    let bytes = crate::core_multimodal::base64_decode(b64).ok()?;
    if bytes.is_empty() || bytes.len() > MAX_PAYLOAD_BYTES {
        return None;
    }
    Some(bytes)
}

fn read_media_file(path: &str) -> Option<Vec<u8>> {
    let lower = path.to_lowercase();
    let ok_ext = [
        ".pgm", ".ppm", ".bmp", ".png", ".jpg", ".jpeg", ".wav", ".csv", ".md", ".tsv",
    ]
    .iter()
    .any(|e| lower.ends_with(e));
    if !ok_ext {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_PAYLOAD_BYTES as u64 {
        return None;
    }
    std::fs::read(path).ok()
}

/// Text payload: inline text, `file:<path>.csv/.md`, or base64 of
/// UTF-8 when it decodes to mostly-printable text. Literal `\n`
/// escapes are expanded (query-form convention from sweep_nlp).
fn decode_text_payload(payload: &str) -> Option<String> {
    let p = payload.trim();
    if strip_prefix(p, &["file:"]).is_some() { return None; } // see decode_payload
    if !p.contains('\n') && !p.contains(',') && !p.contains('|') && p.len() > 40 {
        if let Some(bytes) = decode_payload(p) {
            if let Ok(s) = String::from_utf8(bytes) {
                if s.chars().filter(|c| !c.is_control() || *c == '\n').count() * 10
                    >= s.chars().count() * 9
                {
                    return Some(s);
                }
            }
        }
    }
    Some(p.replace("\\n", "\n"))
}

// ================= image decoding =================

#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// Row-major RGB.
    pub rgb: Vec<[u8; 3]>,
}

impl Image {
    pub fn luminance(&self, x: usize, y: usize) -> f64 {
        let [r, g, b] = self.rgb[y * self.width + x];
        0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64
    }
    fn gray(&self) -> Vec<f64> {
        (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| self.luminance(x, y)))
            .collect()
    }
}

/// Decode image bytes: PGM/PPM (P2/P3/P5/P6) and BMP (8/24/32bpp
/// uncompressed) natively here; PNG/JPEG/BMP via the existing
/// bounded `image_input` decoder.
pub fn decode_image(bytes: &[u8]) -> Option<Image> {
    if bytes.len() > MAX_PAYLOAD_BYTES {
        return None;
    }
    if bytes.starts_with(b"P2")
        || bytes.starts_with(b"P3")
        || bytes.starts_with(b"P5")
        || bytes.starts_with(b"P6")
    {
        return decode_pnm(bytes);
    }
    if bytes.starts_with(b"BM") {
        if let Some(img) = decode_bmp(bytes) {
            return Some(img);
        }
    }
    let decoded = crate::image_input::decode_image_bytes(bytes).ok()?;
    let (w, h) = (decoded.width() as usize, decoded.height() as usize);
    if w == 0 || h == 0 || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE || w * h > MAX_IMAGE_PIXELS {
        return None;
    }
    let rgb = decoded.pixels().map(|p| [p[0], p[1], p[2]]).collect();
    Some(Image {
        width: w,
        height: h,
        rgb,
    })
}

fn check_dims(w: usize, h: usize) -> Option<()> {
    if w == 0
        || h == 0
        || w > MAX_IMAGE_SIDE
        || h > MAX_IMAGE_SIDE
        || w.checked_mul(h)? > MAX_IMAGE_PIXELS
    {
        None
    } else {
        Some(())
    }
}

fn decode_pnm(bytes: &[u8]) -> Option<Image> {
    let magic = &bytes[0..2];
    let channels = if magic == b"P3" || magic == b"P6" {
        3
    } else {
        1
    };
    let binary = magic == b"P5" || magic == b"P6";
    // Header tokens, '#' comments to end of line.
    let mut pos = 2usize;
    let mut tokens: Vec<usize> = Vec::new();
    while tokens.len() < 3 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return None;
        }
        tokens.push(std::str::from_utf8(&bytes[start..pos]).ok()?.parse().ok()?);
    }
    let (w, h, maxval) = (tokens[0], tokens[1], tokens[2]);
    check_dims(w, h)?;
    if maxval == 0 || maxval > 65535 {
        return None;
    }
    let scale = |v: usize| -> u8 { ((v * 255 + maxval / 2) / maxval).min(255) as u8 };
    let mut rgb = Vec::with_capacity(w * h);
    if binary {
        pos += 1; // single whitespace after maxval
        let bytes_per = if maxval > 255 { 2 } else { 1 };
        let need = w * h * channels * bytes_per;
        if bytes.len() < pos + need {
            return None;
        }
        let data = &bytes[pos..pos + need];
        let sample = |i: usize| -> usize {
            if bytes_per == 2 {
                ((data[2 * i] as usize) << 8) | data[2 * i + 1] as usize
            } else {
                data[i] as usize
            }
        };
        for px in 0..w * h {
            if channels == 3 {
                rgb.push([
                    scale(sample(3 * px)),
                    scale(sample(3 * px + 1)),
                    scale(sample(3 * px + 2)),
                ]);
            } else {
                let v = scale(sample(px));
                rgb.push([v, v, v]);
            }
        }
    } else {
        let text = std::str::from_utf8(&bytes[pos..]).ok()?;
        let mut nums = text.split_whitespace();
        for _ in 0..w * h {
            if channels == 3 {
                let r: usize = nums.next()?.parse().ok()?;
                let g: usize = nums.next()?.parse().ok()?;
                let b: usize = nums.next()?.parse().ok()?;
                rgb.push([scale(r), scale(g), scale(b)]);
            } else {
                let v = scale(nums.next()?.parse().ok()?);
                rgb.push([v, v, v]);
            }
        }
    }
    Some(Image {
        width: w,
        height: h,
        rgb,
    })
}

fn decode_bmp(bytes: &[u8]) -> Option<Image> {
    if bytes.len() < 54 {
        return None;
    }
    let u16le = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap()) as usize;
    let u32le = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
    let i32le = |o: usize| i32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let data_off = u32le(10);
    let header_size = u32le(14);
    if header_size < 40 {
        return None;
    }
    let w_signed = i32le(18);
    let h_signed = i32le(22);
    let bpp = u16le(28);
    let compression = u32le(30);
    if compression != 0 || w_signed <= 0 || h_signed == 0 {
        return None;
    }
    let (w, h) = (w_signed as usize, h_signed.unsigned_abs() as usize);
    check_dims(w, h)?;
    let top_down = h_signed < 0;
    let row_stride = ((bpp * w + 31) / 32) * 4;
    if data_off + row_stride * h > bytes.len() {
        return None;
    }
    // 8bpp palette sits right after the info header.
    let palette_off = 14 + header_size;
    let mut rgb = vec![[0u8; 3]; w * h];
    for row in 0..h {
        let src_row = if top_down { row } else { h - 1 - row };
        let base = data_off + src_row * row_stride;
        for x in 0..w {
            let px = match bpp {
                24 => {
                    let o = base + 3 * x;
                    [bytes[o + 2], bytes[o + 1], bytes[o]]
                }
                32 => {
                    let o = base + 4 * x;
                    [bytes[o + 2], bytes[o + 1], bytes[o]]
                }
                8 => {
                    let idx = bytes[base + x] as usize;
                    let o = palette_off + 4 * idx;
                    if o + 2 >= bytes.len() {
                        return None;
                    }
                    [bytes[o + 2], bytes[o + 1], bytes[o]]
                }
                _ => return None,
            };
            rgb[row * w + x] = px;
        }
    }
    Some(Image {
        width: w,
        height: h,
        rgb,
    })
}

// ================= image statistics / caption scaffold =================

const COLOR_NAMES: &[(&str, [u8; 3])] = &[
    ("black", [0, 0, 0]),
    ("white", [255, 255, 255]),
    ("gray", [128, 128, 128]),
    ("red", [220, 30, 30]),
    ("orange", [240, 140, 20]),
    ("yellow", [240, 220, 40]),
    ("green", [40, 180, 60]),
    ("teal", [20, 170, 170]),
    ("blue", [40, 80, 220]),
    ("purple", [140, 60, 200]),
    ("pink", [240, 150, 190]),
    ("brown", [140, 90, 50]),
];

pub fn nearest_color_name(r: u8, g: u8, b: u8) -> &'static str {
    COLOR_NAMES
        .iter()
        .min_by_key(|(_, c)| {
            let d = |a: u8, b: u8| (a as i32 - b as i32).pow(2);
            d(r, c[0]) + d(g, c[1]) + d(b, c[2])
        })
        .map(|(n, _)| *n)
        .unwrap_or("gray")
}

#[derive(Clone, Debug)]
pub struct ImageStats {
    pub width: usize,
    pub height: usize,
    pub mean_rgb: [f64; 3],
    pub mean_luminance: f64,
    pub luminance_std: f64,
    pub luminance_min: f64,
    pub luminance_max: f64,
    /// 8-bin luminance histogram, fractions summing to 1.
    pub histogram: [f64; 8],
    /// Shannon entropy of the 256-level luminance distribution, bits.
    pub entropy_bits: f64,
    /// (name, rgb, fraction) most common quantized colors.
    pub dominant_colors: Vec<(&'static str, [u8; 3], f64)>,
    /// Fraction of interior pixels with strong Sobel gradient.
    pub edge_density: f64,
    /// Variance of the Laplacian (focus/sharpness proxy).
    pub sharpness: f64,
    /// Hasler–Süsstrunk colorfulness metric.
    pub colorfulness: f64,
    pub mean_saturation: f64,
    pub ahash: u64,
    pub dhash: u64,
}

fn downsample_gray(img: &Image, tw: usize, th: usize) -> Vec<f64> {
    let gray = img.gray();
    let mut out = vec![0.0; tw * th];
    for ty in 0..th {
        for tx in 0..tw {
            let x0 = tx * img.width / tw;
            let x1 = ((tx + 1) * img.width / tw).max(x0 + 1).min(img.width);
            let y0 = ty * img.height / th;
            let y1 = ((ty + 1) * img.height / th).max(y0 + 1).min(img.height);
            let mut sum = 0.0;
            let mut n = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += gray[y * img.width + x];
                    n += 1;
                }
            }
            out[ty * tw + tx] = sum / n.max(1) as f64;
        }
    }
    out
}

pub fn image_stats(img: &Image) -> ImageStats {
    let n = img.rgb.len().max(1) as f64;
    let mut mean_rgb = [0.0; 3];
    for px in &img.rgb {
        for c in 0..3 {
            mean_rgb[c] += px[c] as f64;
        }
    }
    for c in 0..3 {
        mean_rgb[c] /= n;
    }
    let gray = img.gray();
    let mean_lum = gray.iter().sum::<f64>() / n;
    let var = gray.iter().map(|v| (v - mean_lum).powi(2)).sum::<f64>() / n;
    let mut histogram = [0.0; 8];
    let mut levels = [0usize; 256];
    for v in &gray {
        histogram[((*v as usize) / 32).min(7)] += 1.0 / n;
        levels[(*v).round().clamp(0.0, 255.0) as usize] += 1;
    }
    let entropy_bits = levels
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum();
    // Dominant colors: 4 bits/channel buckets, bucket-mean color.
    let mut buckets: HashMap<(u8, u8, u8), (usize, [f64; 3])> = HashMap::new();
    for px in &img.rgb {
        let key = (px[0] >> 4, px[1] >> 4, px[2] >> 4);
        let e = buckets.entry(key).or_insert((0, [0.0; 3]));
        e.0 += 1;
        for c in 0..3 {
            e.1[c] += px[c] as f64;
        }
    }
    let mut dom: Vec<(&'static str, [u8; 3], f64)> = buckets
        .values()
        .map(|(count, sums)| {
            let rgb = [
                (sums[0] / *count as f64).round() as u8,
                (sums[1] / *count as f64).round() as u8,
                (sums[2] / *count as f64).round() as u8,
            ];
            (
                nearest_color_name(rgb[0], rgb[1], rgb[2]),
                rgb,
                *count as f64 / n,
            )
        })
        .collect();
    dom.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    dom.truncate(3);
    // Sobel edge density + Laplacian variance.
    let (w, h) = (img.width, img.height);
    let (mut strong, mut interior) = (0usize, 0usize);
    let mut lap: Vec<f64> = Vec::new();
    if w >= 3 && h >= 3 {
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let g = |dx: isize, dy: isize| {
                    gray[((y as isize + dy) as usize) * w + (x as isize + dx) as usize]
                };
                let gx =
                    -g(-1, -1) - 2.0 * g(-1, 0) - g(-1, 1) + g(1, -1) + 2.0 * g(1, 0) + g(1, 1);
                let gy =
                    -g(-1, -1) - 2.0 * g(0, -1) - g(1, -1) + g(-1, 1) + 2.0 * g(0, 1) + g(1, 1);
                if (gx * gx + gy * gy).sqrt() > 128.0 {
                    strong += 1;
                }
                interior += 1;
                lap.push(g(0, -1) + g(0, 1) + g(-1, 0) + g(1, 0) - 4.0 * g(0, 0));
            }
        }
    }
    let lap_mean = if lap.is_empty() {
        0.0
    } else {
        lap.iter().sum::<f64>() / lap.len() as f64
    };
    let sharpness = if lap.is_empty() {
        0.0
    } else {
        lap.iter().map(|v| (v - lap_mean).powi(2)).sum::<f64>() / lap.len() as f64
    };
    // Colorfulness (Hasler & Süsstrunk 2003) + mean saturation.
    let (mut rg, mut yb) = (Vec::new(), Vec::new());
    let mut sat_sum = 0.0;
    for px in &img.rgb {
        let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
        rg.push(r - g);
        yb.push(0.5 * (r + g) - b);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        sat_sum += if mx > 0.0 { (mx - mn) / mx } else { 0.0 };
    }
    let mean_std = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / n;
        (
            m,
            (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt(),
        )
    };
    let (m_rg, s_rg) = mean_std(&rg);
    let (m_yb, s_yb) = mean_std(&yb);
    let colorfulness =
        (s_rg * s_rg + s_yb * s_yb).sqrt() + 0.3 * (m_rg * m_rg + m_yb * m_yb).sqrt();
    // aHash / dHash over downsampled luminance.
    let small = downsample_gray(img, 8, 8);
    let small_mean = small.iter().sum::<f64>() / 64.0;
    let mut ahash = 0u64;
    for (i, v) in small.iter().enumerate() {
        if *v > small_mean {
            ahash |= 1 << (63 - i);
        }
    }
    let wide = downsample_gray(img, 9, 8);
    let mut dhash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            if wide[y * 9 + x] > wide[y * 9 + x + 1] {
                dhash |= 1 << (63 - (y * 8 + x));
            }
        }
    }
    ImageStats {
        width: w,
        height: h,
        mean_rgb,
        mean_luminance: mean_lum,
        luminance_std: var.sqrt(),
        luminance_min: gray.iter().cloned().fold(f64::INFINITY, f64::min),
        luminance_max: gray.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        histogram,
        entropy_bits,
        dominant_colors: dom,
        edge_density: if interior > 0 {
            strong as f64 / interior as f64
        } else {
            0.0
        },
        sharpness,
        colorfulness,
        mean_saturation: sat_sum / n,
        ahash,
        dhash,
    }
}

/// Statistical caption scaffold — deliberately NOT a semantic
/// caption: orientation, palette, brightness/contrast/texture and
/// left/right/top/bottom luminance layout, all measured.
pub fn caption_scaffold(img: &Image, st: &ImageStats) -> String {
    let orientation = if st.width > st.height {
        "landscape"
    } else if st.height > st.width {
        "portrait"
    } else {
        "square"
    };
    let brightness = if st.mean_luminance < 64.0 {
        "dark"
    } else if st.mean_luminance < 128.0 {
        "dim"
    } else if st.mean_luminance < 192.0 {
        "bright"
    } else {
        "very bright"
    };
    let contrast = if st.luminance_std < 20.0 {
        "low-contrast"
    } else if st.luminance_std < 55.0 {
        "moderate-contrast"
    } else {
        "high-contrast"
    };
    let texture = if st.edge_density < 0.02 {
        "smooth, mostly flat areas"
    } else if st.edge_density < 0.12 {
        "moderate detail"
    } else {
        "busy, high-frequency detail"
    };
    let palette = st
        .dominant_colors
        .iter()
        .map(|(name, _, frac)| format!("{name} ({:.0}%)", frac * 100.0))
        .collect::<Vec<_>>()
        .join(", ");
    let half_mean = |x0: usize, x1: usize, y0: usize, y1: usize| -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for y in y0..y1.max(y0 + 1).min(img.height) {
            for x in x0..x1.max(x0 + 1).min(img.width) {
                sum += img.luminance(x, y);
                cnt += 1;
            }
        }
        sum / cnt.max(1) as f64
    };
    let left = half_mean(0, img.width / 2, 0, img.height);
    let right = half_mean(img.width / 2, img.width, 0, img.height);
    let layout = if (left - right).abs() < 8.0 {
        "evenly lit left-to-right".to_string()
    } else if left > right {
        "brighter on the left than the right".to_string()
    } else {
        "brighter on the right than the left".to_string()
    };
    let color_note = if st.mean_saturation < 0.05 {
        "essentially grayscale"
    } else if st.colorfulness > 60.0 {
        "vividly colored"
    } else {
        "muted color"
    };
    format!(
        "A {orientation} {}x{} image, {brightness} and {contrast}, {color_note}, with {texture}; \
         dominant colors: {palette}; {layout}. \
         (Statistical caption scaffold from measured pixels — no vision model, no object/scene recognition.)",
        st.width, st.height
    )
}

fn image_answer(payload: &str, mode: &str) -> Option<MultimodalAnswer> {
    let bytes = decode_payload(payload)?;
    let img = decode_image(&bytes)?;
    let st = image_stats(&img);
    match mode {
        "caption" => ans(caption_scaffold(&img, &st), 0.85, "image-caption-scaffold"),
        "hash" => ans(
            format!(
                "aHash {:016x}, dHash {:016x} ({}x{} image; Hamming distance <= 5 usually means near-duplicate)",
                st.ahash, st.dhash, st.width, st.height
            ),
            0.98,
            "image-stats",
        ),
        _ => {
            let palette = st
                .dominant_colors
                .iter()
                .map(|(name, rgb, frac)| {
                    format!("{name} rgb({},{},{}) {:.1}%", rgb[0], rgb[1], rgb[2], frac * 100.0)
                })
                .collect::<Vec<_>>()
                .join("; ");
            let hist = st
                .histogram
                .iter()
                .map(|f| format!("{:.0}%", f * 100.0))
                .collect::<Vec<_>>()
                .join("/");
            ans(
                format!(
                    "{}x{} image; mean RGB ({:.0},{:.0},{:.0}); luminance mean {:.1}, std {:.1}, range {:.0}-{:.0}; \
                     histogram (8 bins) {hist}; entropy {:.2} bits; dominant colors: {palette}; \
                     edge density {:.3}; sharpness (Laplacian var) {:.0}; colorfulness {:.1}; mean saturation {:.2}; \
                     aHash {:016x}, dHash {:016x}",
                    st.width,
                    st.height,
                    st.mean_rgb[0],
                    st.mean_rgb[1],
                    st.mean_rgb[2],
                    st.mean_luminance,
                    st.luminance_std,
                    st.luminance_min,
                    st.luminance_max,
                    st.entropy_bits,
                    st.edge_density,
                    st.sharpness,
                    st.colorfulness,
                    st.mean_saturation,
                    st.ahash,
                    st.dhash
                ),
                0.98,
                "image-stats",
            )
        }
    }
}

// ================= OCR-lite (5x7 template matching) =================

/// Built-in 5x7 bitmap font templates: uppercase, digits, common
/// punctuation. This is the entire "model" — clean rendered or
/// printed text in a similar sans face matches; handwriting,
/// serif/proportional scene text and lowercase are out of scope
/// (lowercase input glyphs match their nearest uppercase template
/// at reduced score, or decline by low confidence).
pub const GLYPHS: &[(char, [&str; 7])] = &[
    (
        'A',
        [
            "01110", "10001", "10001", "11111", "10001", "10001", "10001",
        ],
    ),
    (
        'B',
        [
            "11110", "10001", "10001", "11110", "10001", "10001", "11110",
        ],
    ),
    (
        'C',
        [
            "01110", "10001", "10000", "10000", "10000", "10001", "01110",
        ],
    ),
    (
        'D',
        [
            "11100", "10010", "10001", "10001", "10001", "10010", "11100",
        ],
    ),
    (
        'E',
        [
            "11111", "10000", "10000", "11110", "10000", "10000", "11111",
        ],
    ),
    (
        'F',
        [
            "11111", "10000", "10000", "11110", "10000", "10000", "10000",
        ],
    ),
    (
        'G',
        [
            "01110", "10001", "10000", "10111", "10001", "10001", "01111",
        ],
    ),
    (
        'H',
        [
            "10001", "10001", "10001", "11111", "10001", "10001", "10001",
        ],
    ),
    (
        'I',
        [
            "01110", "00100", "00100", "00100", "00100", "00100", "01110",
        ],
    ),
    (
        'J',
        [
            "00111", "00010", "00010", "00010", "00010", "10010", "01100",
        ],
    ),
    (
        'K',
        [
            "10001", "10010", "10100", "11000", "10100", "10010", "10001",
        ],
    ),
    (
        'L',
        [
            "10000", "10000", "10000", "10000", "10000", "10000", "11111",
        ],
    ),
    (
        'M',
        [
            "10001", "11011", "10101", "10101", "10001", "10001", "10001",
        ],
    ),
    (
        'N',
        [
            "10001", "11001", "10101", "10011", "10001", "10001", "10001",
        ],
    ),
    (
        'O',
        [
            "01110", "10001", "10001", "10001", "10001", "10001", "01110",
        ],
    ),
    (
        'P',
        [
            "11110", "10001", "10001", "11110", "10000", "10000", "10000",
        ],
    ),
    (
        'Q',
        [
            "01110", "10001", "10001", "10001", "10101", "10010", "01101",
        ],
    ),
    (
        'R',
        [
            "11110", "10001", "10001", "11110", "10100", "10010", "10001",
        ],
    ),
    (
        'S',
        [
            "01111", "10000", "10000", "01110", "00001", "00001", "11110",
        ],
    ),
    (
        'T',
        [
            "11111", "00100", "00100", "00100", "00100", "00100", "00100",
        ],
    ),
    (
        'U',
        [
            "10001", "10001", "10001", "10001", "10001", "10001", "01110",
        ],
    ),
    (
        'V',
        [
            "10001", "10001", "10001", "10001", "10001", "01010", "00100",
        ],
    ),
    (
        'W',
        [
            "10001", "10001", "10001", "10101", "10101", "10101", "01010",
        ],
    ),
    (
        'X',
        [
            "10001", "01010", "00100", "00100", "00100", "01010", "10001",
        ],
    ),
    (
        'Y',
        [
            "10001", "10001", "01010", "00100", "00100", "00100", "00100",
        ],
    ),
    (
        'Z',
        [
            "11111", "00001", "00010", "00100", "01000", "10000", "11111",
        ],
    ),
    (
        '0',
        [
            "01110", "10001", "10011", "10101", "11001", "10001", "01110",
        ],
    ),
    (
        '1',
        [
            "00100", "01100", "00100", "00100", "00100", "00100", "01110",
        ],
    ),
    (
        '2',
        [
            "01110", "10001", "00001", "00110", "01000", "10000", "11111",
        ],
    ),
    (
        '3',
        [
            "11111", "00010", "00100", "00010", "00001", "10001", "01110",
        ],
    ),
    (
        '4',
        [
            "00010", "00110", "01010", "10010", "11111", "00010", "00010",
        ],
    ),
    (
        '5',
        [
            "11111", "10000", "11110", "00001", "00001", "10001", "01110",
        ],
    ),
    (
        '6',
        [
            "00110", "01000", "10000", "11110", "10001", "10001", "01110",
        ],
    ),
    (
        '7',
        [
            "11111", "00001", "00010", "00100", "01000", "01000", "01000",
        ],
    ),
    (
        '8',
        [
            "01110", "10001", "10001", "01110", "10001", "10001", "01110",
        ],
    ),
    (
        '9',
        [
            "01110", "10001", "10001", "01111", "00001", "00010", "01100",
        ],
    ),
    (
        '.',
        [
            "00000", "00000", "00000", "00000", "00000", "01100", "01100",
        ],
    ),
    (
        ',',
        [
            "00000", "00000", "00000", "00000", "01100", "00100", "01000",
        ],
    ),
    (
        '!',
        [
            "00100", "00100", "00100", "00100", "00100", "00000", "00100",
        ],
    ),
    (
        '?',
        [
            "01110", "10001", "00001", "00110", "00100", "00000", "00100",
        ],
    ),
    (
        '-',
        [
            "00000", "00000", "00000", "01110", "00000", "00000", "00000",
        ],
    ),
    (
        ':',
        [
            "00000", "01100", "01100", "00000", "01100", "01100", "00000",
        ],
    ),
    (
        ';',
        [
            "00000", "01100", "01100", "00000", "01100", "00100", "01000",
        ],
    ),
    (
        '/',
        [
            "00001", "00010", "00010", "00100", "01000", "01000", "10000",
        ],
    ),
    (
        '\'',
        [
            "00100", "00100", "01000", "00000", "00000", "00000", "00000",
        ],
    ),
    (
        '(',
        [
            "00010", "00100", "01000", "01000", "01000", "00100", "00010",
        ],
    ),
    (
        ')',
        [
            "01000", "00100", "00010", "00010", "00010", "00100", "01000",
        ],
    ),
    (
        '+',
        [
            "00000", "00100", "00100", "01110", "00100", "00100", "00000",
        ],
    ),
    (
        '=',
        [
            "00000", "00000", "11111", "00000", "11111", "00000", "00000",
        ],
    ),
    (
        '%',
        [
            "11001", "11010", "00010", "00100", "01000", "01011", "10011",
        ],
    ),
    (
        '*',
        [
            "00000", "10101", "01110", "11111", "01110", "10101", "00000",
        ],
    ),
    (
        '#',
        [
            "01010", "01010", "11111", "01010", "11111", "01010", "01010",
        ],
    ),
    (
        '$',
        [
            "00100", "01111", "10100", "01110", "00101", "11110", "00100",
        ],
    ),
    (
        '@',
        [
            "01110", "10001", "10111", "10101", "10110", "10000", "01110",
        ],
    ),
    (
        '&',
        [
            "01100", "10010", "10100", "01000", "10101", "10010", "01101",
        ],
    ),
    (
        '_',
        [
            "00000", "00000", "00000", "00000", "00000", "00000", "11111",
        ],
    ),
    (
        '"',
        [
            "01010", "01010", "01010", "00000", "00000", "00000", "00000",
        ],
    ),
];

fn glyph_template(idx: usize) -> [f32; 35] {
    let mut out = [0.0f32; 35];
    for (y, row) in GLYPHS[idx].1.iter().enumerate() {
        for (x, b) in row.bytes().enumerate() {
            out[y * 5 + x] = if b == b'1' { 1.0 } else { -1.0 };
        }
    }
    out
}

/// CPU reference for template scoring: scores[i] = dot(template_i,
/// cell) / 35 in [-1, 1]; 1.0 is an exact glyph match.
pub fn cpu_template_scores(cell: &[f32; 35]) -> Vec<f32> {
    (0..GLYPHS.len())
        .map(|i| {
            let t = glyph_template(i);
            t.iter().zip(cell).map(|(a, b)| a * b).sum::<f32>() / 35.0
        })
        .collect()
}

/// Dense template scoring dispatched through gpu_pseudo (wgpu
/// matvec kernel when a physical adapter / explicit GPU choice is
/// available, identical CPU equations otherwise). Returns
/// (scores, backend) so callers can report where it ran.
pub fn template_scores(cell: &[f32; 35]) -> (Vec<f32>, &'static str) {
    let rows = GLYPHS.len();
    let mut weights = Vec::with_capacity(rows * 35);
    for i in 0..rows {
        weights.extend_from_slice(&glyph_template(i));
    }
    let d = crate::gpu_pseudo::matvec_act(
        rows,
        35,
        &weights,
        None,
        cell,
        crate::gpu_pseudo::Activation::Identity,
        false,
    );
    (d.value.iter().map(|v| v / 35.0).collect(), d.backend)
}

/// Otsu threshold over luminance; ink = minority side.
fn binarize(img: &Image) -> Vec<bool> {
    let gray = img.gray();
    let mut hist = [0usize; 256];
    for v in &gray {
        hist[v.round().clamp(0.0, 255.0) as usize] += 1;
    }
    let total = gray.len() as f64;
    let sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut sum_bg, mut w_bg) = (0.0f64, 0usize);
    let (mut best_var, mut threshold) = (-1.0f64, 127usize);
    for (i, &c) in hist.iter().enumerate() {
        w_bg += c;
        if w_bg == 0 || w_bg as f64 >= total {
            continue;
        }
        sum_bg += i as f64 * c as f64;
        let w_fg = total - w_bg as f64;
        let (m_bg, m_fg) = (sum_bg / w_bg as f64, (sum - sum_bg) / w_fg);
        let between = w_bg as f64 * w_fg * (m_bg - m_fg).powi(2);
        if between > best_var {
            best_var = between;
            threshold = i;
        }
    }
    let dark: Vec<bool> = gray.iter().map(|v| *v <= threshold as f64).collect();
    let dark_count = dark.iter().filter(|&&d| d).count();
    // Ink is the minority; light-on-dark text inverts.
    if dark_count * 2 > gray.len() {
        dark.iter().map(|d| !d).collect()
    } else {
        dark
    }
}

#[derive(Clone, Debug)]
pub struct OcrResult {
    pub text: String,
    /// Mean best-template score in [-1, 1]; 1 = exact template font.
    pub mean_score: f64,
    pub glyphs: usize,
    pub lines: usize,
    pub backend: &'static str,
}

/// Segment (row-projection lines, column-projection glyphs, wide
/// segment splitting, gap-based spaces) then template-match each
/// glyph normalized to 5x7 with position preserved within the line
/// band (so '.' stays at the baseline).
pub fn ocr_lite(img: &Image) -> Option<OcrResult> {
    let (w, h) = (img.width, img.height);
    if w < 5 || h < 7 {
        return None;
    }
    let mut ink = binarize(img);
    // Despeckle: drop ink pixels with no ink neighbour.
    let orig = ink.clone();
    for y in 0..h {
        for x in 0..w {
            if !orig[y * w + x] {
                continue;
            }
            let mut neighbours = 0;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx >= 0
                        && ny >= 0
                        && (nx as usize) < w
                        && (ny as usize) < h
                        && orig[ny as usize * w + nx as usize]
                    {
                        neighbours += 1;
                    }
                }
            }
            if neighbours == 0 {
                ink[y * w + x] = false;
            }
        }
    }
    // Line bands from row projection.
    let row_ink: Vec<usize> = (0..h)
        .map(|y| (0..w).filter(|&x| ink[y * w + x]).count())
        .collect();
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut y = 0;
    while y < h {
        if row_ink[y] == 0 {
            y += 1;
            continue;
        }
        let top = y;
        while y < h && row_ink[y] > 0 {
            y += 1;
        }
        if y - top >= 3 {
            bands.push((top, y));
        }
    }
    if bands.is_empty() {
        return None;
    }
    let mut out_lines: Vec<String> = Vec::new();
    let (mut score_sum, mut glyph_count) = (0.0f64, 0usize);
    let mut backend = "cpu";
    for (top, bottom) in &bands {
        let (top, bottom) = (*top, *bottom);
        let line_h = (bottom - top) as f64;
        let scale = line_h / 7.0;
        let col_ink: Vec<usize> = (0..w)
            .map(|x| (top..bottom).filter(|&yy| ink[yy * w + x]).count())
            .collect();
        // Glyph segments from column projection.
        let mut segments: Vec<(usize, usize)> = Vec::new();
        let mut x = 0;
        while x < w {
            if col_ink[x] == 0 {
                x += 1;
                continue;
            }
            let left = x;
            while x < w && col_ink[x] > 0 {
                x += 1;
            }
            segments.push((left, x));
        }
        // Split merged (touching) glyphs into expected-width cells.
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for (l, r) in segments {
            let width = (r - l) as f64;
            let expected = 6.0 * scale; // 5 glyph + 1 spacing
            if width > 6.5 * scale {
                let k = (width / expected).round().max(2.0) as usize;
                for i in 0..k {
                    cells.push((l + (r - l) * i / k, l + (r - l) * (i + 1) / k));
                }
            } else {
                cells.push((l, r));
            }
        }
        let mut line = String::new();
        let mut prev_right: Option<usize> = None;
        for (l, r) in cells {
            let ink_count: usize = (top..bottom)
                .map(|yy| (l..r).filter(|&xx| ink[yy * w + xx]).count())
                .sum();
            if ink_count < 3 {
                continue;
            }
            if let Some(pr) = prev_right {
                if (l as f64 - pr as f64) > 2.5 * scale && !line.is_empty() {
                    line.push(' ');
                }
            }
            prev_right = Some(r);
            // Normalize to 5x7: pad segment to 5*scale wide, centred,
            // rows = full line band (baseline position preserved).
            let cell_w = 5.0 * scale;
            let cx = (l + r) as f64 / 2.0;
            let x0 = cx - cell_w / 2.0;
            let mut cell = [0.0f32; 35];
            for cy in 0..7 {
                for cx2 in 0..5 {
                    let sx0 = x0 + cx2 as f64 * scale;
                    let sy0 = top as f64 + cy as f64 * scale;
                    let (mut hit, mut tot) = (0usize, 0usize);
                    let mut sy = sy0.floor() as isize;
                    while (sy as f64) < sy0 + scale {
                        let mut sx = sx0.floor() as isize;
                        while (sx as f64) < sx0 + scale {
                            if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                                tot += 1;
                                if ink[sy as usize * w + sx as usize] {
                                    hit += 1;
                                }
                            }
                            sx += 1;
                        }
                        sy += 1;
                    }
                    cell[cy * 5 + cx2] = if tot > 0 && hit * 2 >= tot { 1.0 } else { -1.0 };
                }
            }
            let (scores, b) = template_scores(&cell);
            backend = b;
            let (best_idx, best) = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, s)| (i, *s))
                .unwrap_or((0, -1.0));
            score_sum += best as f64;
            glyph_count += 1;
            if best < 0.25 {
                line.push('\u{fffd}');
            } else {
                line.push(GLYPHS[best_idx].0);
            }
        }
        let line = line.trim().to_string();
        if !line.is_empty() {
            out_lines.push(line);
        }
    }
    if glyph_count == 0 || out_lines.is_empty() {
        return None;
    }
    Some(OcrResult {
        text: out_lines.join("\n"),
        mean_score: score_sum / glyph_count as f64,
        glyphs: glyph_count,
        lines: out_lines.len(),
        backend,
    })
}

fn ocr_answer(payload: &str) -> Option<MultimodalAnswer> {
    let bytes = decode_payload(payload)?;
    let img = decode_image(&bytes)?;
    let r = ocr_lite(&img)?;
    // Score 1.0 (exact template font) -> 0.97; 0.5 -> ~0.80 floor.
    let conf = (0.55 + 0.42 * r.mean_score).clamp(0.0, 0.97) as f32;
    ans(
        format!(
            "{}\n(OCR-lite: {} glyph(s), {} line(s), mean template score {:.2}, dense scoring on {}; \
             5x7 template matching only — not a general OCR engine)",
            r.text, r.glyphs, r.lines, r.mean_score, r.backend
        ),
        conf,
        "ocr-lite",
    )
}

// ================= audio analysis =================

/// WAV -> mono f32. PCM16/float32 go through the existing
/// `core_multimodal` decoder; PCM8/24/32-int use the fallback here.
pub fn decode_wav(bytes: &[u8]) -> Option<(Vec<f32>, u32)> {
    if let Ok((pcm, rate)) = crate::core_multimodal::decode_wav_mono(bytes) {
        if pcm.len() <= MAX_AUDIO_SAMPLES {
            return Some((pcm, rate));
        }
        return None;
    }
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let (mut fmt_tag, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + size).min(bytes.len())];
        match id {
            b"fmt " if body.len() >= 16 => {
                fmt_tag = u16::from_le_bytes(body[0..2].try_into().unwrap());
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    let data = data?;
    if fmt_tag != 1 || channels == 0 || rate == 0 {
        return None;
    }
    let ch = channels as usize;
    let bytes_per = (bits as usize) / 8;
    if !matches!(bits, 8 | 24 | 32) || bytes_per == 0 {
        return None;
    }
    let frames = data.len() / (bytes_per * ch);
    if frames == 0 || frames > MAX_AUDIO_SAMPLES {
        return None;
    }
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let o = (f * ch + c) * bytes_per;
            let v = match bits {
                8 => (data[o] as f32 - 128.0) / 128.0,
                24 => {
                    let raw = (data[o] as i32)
                        | ((data[o + 1] as i32) << 8)
                        | ((data[o + 2] as i32) << 16);
                    let signed = if raw & 0x80_0000 != 0 {
                        raw - 0x100_0000
                    } else {
                        raw
                    };
                    signed as f32 / 8_388_608.0
                }
                _ => {
                    i32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as f32 / 2_147_483_648.0
                }
            };
            acc += v;
        }
        mono.push((acc / ch as f32).clamp(-1.0, 1.0));
    }
    Some((mono, rate))
}

#[derive(Clone, Debug)]
pub struct VoiceSegment {
    pub start_s: f64,
    pub end_s: f64,
    pub rms: f64,
    /// Median autocorrelation pitch over the segment, if voiced.
    pub pitch_hz: Option<f64>,
    pub pitch_clarity: f64,
}

#[derive(Clone, Debug)]
pub struct AudioAnalysis {
    pub sample_rate: u32,
    pub duration_s: f64,
    pub rms: f64,
    pub peak: f64,
    pub dbfs: f64,
    pub zero_crossing_rate: f64,
    pub silence_fraction: f64,
    pub segments: Vec<VoiceSegment>,
    pub median_pitch_hz: Option<f64>,
    pub tempo_bpm: Option<f64>,
    pub spectral_centroid_hz: Option<f64>,
}

/// Autocorrelation pitch (50-600 Hz) with parabolic interpolation.
/// Returns (hz, clarity = normalized peak in [0,1]).
pub fn autocorr_pitch(samples: &[f32], sample_rate: u32) -> Option<(f64, f64)> {
    let sr = sample_rate as f64;
    let min_lag = (sr / 600.0).floor() as usize;
    let max_lag = ((sr / 50.0).ceil() as usize).min(samples.len() / 2);
    if samples.len() < 2 * min_lag + 2 || max_lag <= min_lag {
        return None;
    }
    let mean = samples.iter().sum::<f32>() / samples.len() as f32;
    let x: Vec<f64> = samples.iter().map(|s| (*s - mean) as f64).collect();
    let energy: f64 = x.iter().map(|v| v * v).sum();
    if energy <= 1e-12 {
        return None;
    }
    let corr = |lag: usize| -> f64 {
        let n = x.len() - lag;
        (0..n).map(|i| x[i] * x[i + lag]).sum::<f64>() / energy
    };
    let mut best_lag = min_lag;
    let mut best = f64::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        let c = corr(lag);
        if c > best {
            best = c;
            best_lag = lag;
        }
    }
    if best < 0.3 {
        return None;
    }
    // Octave guard: a pure tone correlates almost as well at 2x/3x
    // the period (and better when the period is non-integer), so
    // take the first local peak reaching 90% of the best score.
    let mut lag = min_lag + 1;
    while lag < best_lag {
        let c = corr(lag);
        if c >= 0.9 * best && c >= corr(lag - 1) && c >= corr(lag + 1) {
            best_lag = lag;
            best = c;
            break;
        }
        lag += 1;
    }
    // Parabolic interpolation around the peak.
    let mut shift = 0.0;
    if best_lag > min_lag && best_lag < max_lag {
        let (a, b, c) = (corr(best_lag - 1), best, corr(best_lag + 1));
        let denom = a - 2.0 * b + c;
        if denom.abs() > 1e-12 {
            shift = 0.5 * (a - c) / denom;
        }
    }
    Some((sr / (best_lag as f64 + shift), best.clamp(0.0, 1.0)))
}

pub fn note_name(freq: f64) -> String {
    if freq <= 0.0 {
        return "?".into();
    }
    let midi = 69.0 + 12.0 * (freq / 440.0).log2();
    let rounded = midi.round() as i32;
    let names = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let name = names[rounded.rem_euclid(12) as usize];
    let octave = rounded.div_euclid(12) - 1;
    let cents = ((midi - rounded as f64) * 100.0).round() as i32;
    format!("{name}{octave} ({cents:+} cents)")
}

/// Energy/ZCR VAD + pitch + tempo + spectral centroid. Transcript
/// hook: segments carry timing/pitch/energy for a future ASR; no
/// words are recognized (no ASR model exists in this tier).
pub fn analyze_audio(samples: &[f32], sample_rate: u32) -> Option<AudioAnalysis> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let sr = sample_rate as f64;
    let duration_s = samples.len() as f64 / sr;
    let rms =
        (samples.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
    let peak = samples.iter().map(|s| s.abs() as f64).fold(0.0, f64::max);
    let dbfs = if rms > 0.0 {
        20.0 * rms.log10()
    } else {
        -120.0
    };
    let crossings = samples
        .windows(2)
        .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
        .count();
    let zcr = crossings as f64 / duration_s.max(1e-9);
    // 20 ms frames: energy VAD with adaptive threshold.
    let frame = ((sr * 0.020) as usize).max(1);
    let frame_rms: Vec<f64> = samples
        .chunks(frame)
        .map(|c| (c.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / c.len() as f64).sqrt())
        .collect();
    let mut sorted = frame_rms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise_floor = sorted.get(sorted.len() / 10).copied().unwrap_or(0.0);
    let threshold = (noise_floor * 4.0).max(0.01).max(peak * 0.05);
    let voiced: Vec<bool> = frame_rms.iter().map(|r| *r > threshold).collect();
    let silence_fraction = if voiced.is_empty() {
        1.0
    } else {
        voiced.iter().filter(|v| !**v).count() as f64 / voiced.len() as f64
    };
    // Merge voiced runs separated by <= 150 ms of silence; drop
    // runs shorter than 60 ms.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < voiced.len() {
        if !voiced[i] {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        let mut gap = 0usize;
        while i < voiced.len() {
            if voiced[i] {
                end = i;
                gap = 0;
            } else {
                gap += 1;
                if gap > 7 {
                    break;
                }
            }
            i += 1;
        }
        if end + 1 - start >= 3 {
            runs.push((start, end + 1));
        }
    }
    let mut segments = Vec::new();
    let mut pitches: Vec<f64> = Vec::new();
    for (fs, fe) in &runs {
        let s0 = fs * frame;
        let s1 = (fe * frame).min(samples.len());
        let seg = &samples[s0..s1];
        let seg_rms =
            (seg.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / seg.len().max(1) as f64).sqrt();
        // Pitch on up to 3 windows across the segment, median.
        let win = ((sr * 0.05) as usize).max(64);
        let mut seg_pitches = Vec::new();
        let mut clarity = 0.0f64;
        if seg.len() >= win {
            for k in 0..3 {
                let off = if seg.len() > win {
                    (seg.len() - win) * k / 2
                } else {
                    0
                };
                if let Some((hz, cl)) = autocorr_pitch(&seg[off..off + win], sample_rate) {
                    seg_pitches.push(hz);
                    clarity = clarity.max(cl);
                }
            }
        }
        seg_pitches.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pitch = if seg_pitches.is_empty() {
            None
        } else {
            let p = seg_pitches[seg_pitches.len() / 2];
            pitches.push(p);
            Some(p)
        };
        segments.push(VoiceSegment {
            start_s: *fs as f64 * 0.020,
            end_s: *fe as f64 * 0.020,
            rms: seg_rms,
            pitch_hz: pitch,
            pitch_clarity: clarity,
        });
    }
    pitches.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_pitch_hz = if pitches.is_empty() {
        None
    } else {
        Some(pitches[pitches.len() / 2])
    };
    // Tempo: autocorrelation of the onset (positive energy-diff)
    // envelope at 10 ms hop, lags for 40-200 BPM.
    let tempo_bpm = {
        let hop = ((sr * 0.010) as usize).max(1);
        let env: Vec<f64> = samples
            .chunks(hop)
            .map(|c| c.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / c.len() as f64)
            .collect();
        let onset: Vec<f64> = env.windows(2).map(|w| (w[1] - w[0]).max(0.0)).collect();
        if onset.len() > 160 {
            let mean = onset.iter().sum::<f64>() / onset.len() as f64;
            let x: Vec<f64> = onset.iter().map(|v| v - mean).collect();
            let energy: f64 = x.iter().map(|v| v * v).sum();
            let mut best: Option<(usize, f64)> = None;
            if energy > 1e-12 {
                for lag in 30..=150usize {
                    if lag >= x.len() {
                        break;
                    }
                    let c: f64 =
                        (0..x.len() - lag).map(|j| x[j] * x[j + lag]).sum::<f64>() / energy;
                    if best.map_or(true, |(_, b)| c > b) {
                        best = Some((lag, c));
                    }
                }
            }
            match best {
                Some((lag, c)) if c > 0.25 => Some(60.0 / (lag as f64 * 0.010)),
                _ => None,
            }
        } else {
            None
        }
    };
    // Spectral centroid: naive DFT magnitudes over a Hann-windowed
    // centre slice (<= 4096 samples, bins to Nyquist).
    let spectral_centroid_hz = {
        let n = samples.len().min(4096);
        if n >= 256 {
            let start = (samples.len() - n) / 2;
            let slice = &samples[start..start + n];
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for bin in 1..n / 2 {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (j, s) in slice.iter().enumerate() {
                    let hann =
                        0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / (n - 1) as f64).cos();
                    let phase = -2.0 * std::f64::consts::PI * bin as f64 * j as f64 / n as f64;
                    re += *s as f64 * hann * phase.cos();
                    im += *s as f64 * hann * phase.sin();
                }
                let mag = (re * re + im * im).sqrt();
                num += mag * bin as f64 * sr / n as f64;
                den += mag;
            }
            if den > 1e-9 {
                Some(num / den)
            } else {
                None
            }
        } else {
            None
        }
    };
    Some(AudioAnalysis {
        sample_rate,
        duration_s,
        rms,
        peak,
        dbfs,
        zero_crossing_rate: zcr,
        silence_fraction,
        segments,
        median_pitch_hz,
        tempo_bpm,
        spectral_centroid_hz,
    })
}

fn audio_answer(payload: &str, transcribe_shape: bool) -> Option<MultimodalAnswer> {
    let bytes = decode_payload(payload)?;
    let (pcm, rate) = decode_wav(&bytes)?;
    let a = analyze_audio(&pcm, rate)?;
    let seg_text = if a.segments.is_empty() {
        "no voiced segments detected".to_string()
    } else {
        a.segments
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let pitch = s
                    .pitch_hz
                    .map(|hz| format!(", pitch {:.0} Hz ({})", hz, note_name(hz)))
                    .unwrap_or_default();
                format!(
                    "[{}] {:.2}-{:.2}s rms {:.3}{}",
                    i + 1,
                    s.start_s,
                    s.end_s,
                    s.rms,
                    pitch
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let pitch_text = a
        .median_pitch_hz
        .map(|hz| format!("median pitch {:.1} Hz ({})", hz, note_name(hz)))
        .unwrap_or_else(|| "no stable pitch".into());
    let tempo_text = a
        .tempo_bpm
        .map(|bpm| format!(", tempo ~{bpm:.0} BPM"))
        .unwrap_or_default();
    let centroid_text = a
        .spectral_centroid_hz
        .map(|hz| format!(", spectral centroid {hz:.0} Hz"))
        .unwrap_or_default();
    let lead = if transcribe_shape {
        "No ASR model exists in the pseudo tier, so no words can be transcribed; \
         transcript hooks (VAD segments with pitch/energy) instead: "
    } else {
        ""
    };
    ans(
        format!(
            "{lead}{:.2}s audio at {} Hz; RMS {:.3} ({:.1} dBFS), peak {:.3}, zero-crossing rate {:.0}/s, \
             silence {:.0}%; {pitch_text}{tempo_text}{centroid_text}; {} voiced segment(s): {seg_text}",
            a.duration_s,
            a.sample_rate,
            a.rms,
            a.dbfs,
            a.peak,
            a.zero_crossing_rate,
            a.silence_fraction * 100.0,
            a.segments.len()
        ),
        0.92,
        "audio-analysis",
    )
}

// ================= video frame-sequence analysis =================

#[derive(Clone, Debug)]
pub struct VideoAnalysis {
    pub frames: usize,
    /// Mean absolute luminance difference between consecutive frames.
    pub frame_diffs: Vec<f64>,
    /// Frame indices (1-based, the first frame of the new scene)
    /// where the diff is a scene cut.
    pub scene_cuts: Vec<usize>,
    pub mean_motion: f64,
    pub static_fraction: f64,
    pub brightness_trend: f64,
}

/// Frame-diff / scene-cut analysis over a decoded frame sequence
/// (frames are resampled to a common 32x32 luminance grid, so
/// mixed sizes still compare). Real container decoding stays with
/// `media_input` (FFmpeg sampled frames); this consumes frames.
pub fn analyze_frames(frames: &[Image]) -> Option<VideoAnalysis> {
    if frames.len() < 2 || frames.len() > MAX_FRAMES {
        return None;
    }
    let total_pixels: usize = frames
        .iter()
        .map(|f| f.width.saturating_mul(f.height))
        .sum();
    if total_pixels > MAX_VIDEO_TOTAL_PIXELS {
        return None;
    }
    let grids: Vec<Vec<f64>> = frames.iter().map(|f| downsample_gray(f, 32, 32)).collect();
    analyze_grids(&grids)
}

fn analyze_grids(grids: &[Vec<f64>]) -> Option<VideoAnalysis> {
    if grids.len() < 2 || grids.len() > MAX_FRAMES {
        return None;
    }
    let brightness: Vec<f64> = grids
        .iter()
        .map(|g| g.iter().sum::<f64>() / g.len() as f64)
        .collect();
    let mut diffs = Vec::new();
    for pair in grids.windows(2) {
        let d = pair[0]
            .iter()
            .zip(&pair[1])
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / pair[0].len() as f64;
        diffs.push(d);
    }
    let mean_diff = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mut sorted_diffs = diffs.clone();
    sorted_diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_diff = sorted_diffs[sorted_diffs.len() / 2];
    // Cut = large absolute change, well above the sequence's own
    // typical (median) motion. Mean+sd would be inflated by the
    // cuts themselves until nothing qualifies.
    let cut_threshold = (2.5 * median_diff).max(18.0);
    let scene_cuts: Vec<usize> = diffs
        .iter()
        .enumerate()
        .filter(|(_, d)| **d > cut_threshold)
        .map(|(i, _)| i + 2) // 1-based index of first frame after cut
        .collect();
    let static_fraction = diffs.iter().filter(|d| **d < 1.0).count() as f64 / diffs.len() as f64;
    // Least-squares brightness slope per frame.
    let n = brightness.len() as f64;
    let (mx, my) = ((n - 1.0) / 2.0, brightness.iter().sum::<f64>() / n);
    let denom: f64 = (0..brightness.len()).map(|i| (i as f64 - mx).powi(2)).sum();
    let brightness_trend = if denom > 0.0 {
        brightness
            .iter()
            .enumerate()
            .map(|(i, b)| (i as f64 - mx) * (b - my))
            .sum::<f64>()
            / denom
    } else {
        0.0
    };
    Some(VideoAnalysis {
        frames: grids.len(),
        frame_diffs: diffs,
        scene_cuts,
        mean_motion: mean_diff,
        static_fraction,
        brightness_trend,
    })
}

fn video_answer(payload: &str) -> Option<MultimodalAnswer> {
    // Frames separated by |||, each a base64/data-URL/file: image.
    let parts: Vec<&str> = payload
        .split("|||")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() < 2 || parts.len() > MAX_FRAMES {
        return None;
    }
    // Aggregate encoded-size cap checked before decoding any frame.
    let encoded_total: usize = parts.iter().map(|p| p.len()).sum();
    if encoded_total > MAX_VIDEO_PAYLOAD_BYTES {
        return None;
    }
    // Stream: decode one frame, reduce it to grid + keyframe stats,
    // drop it. Retained state is 64 tiny grids, never 64 images.
    let mut grids: Vec<Vec<f64>> = Vec::with_capacity(parts.len());
    let mut frame_summaries: Vec<(&'static str, f64)> = Vec::with_capacity(parts.len());
    let mut total_pixels = 0usize;
    for part in &parts {
        let bytes = decode_payload(part)?;
        let frame = decode_image(&bytes)?;
        total_pixels = total_pixels.saturating_add(frame.width.saturating_mul(frame.height));
        if total_pixels > MAX_VIDEO_TOTAL_PIXELS {
            return None;
        }
        grids.push(downsample_gray(&frame, 32, 32));
        let st = image_stats(&frame);
        let color = st
            .dominant_colors
            .first()
            .map(|(name, _, _)| *name)
            .unwrap_or("gray");
        frame_summaries.push((color, st.mean_luminance));
    }
    let a = analyze_grids(&grids)?;
    let keyframes: Vec<String> = std::iter::once(1usize)
        .chain(a.scene_cuts.iter().copied())
        .map(|idx| {
            let (color, luminance) = frame_summaries[idx - 1];
            format!("frame {idx} mostly {color}, luminance {luminance:.0}")
        })
        .collect();
    let cuts = if a.scene_cuts.is_empty() {
        "no scene cuts".to_string()
    } else {
        format!(
            "{} scene cut(s) before frame(s) {}",
            a.scene_cuts.len(),
            a.scene_cuts
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let trend = if a.brightness_trend > 0.5 {
        "brightening over time"
    } else if a.brightness_trend < -0.5 {
        "darkening over time"
    } else {
        "stable brightness"
    };
    ans(
        format!(
            "{} frames; mean frame-to-frame motion {:.1} (mean abs luminance diff), {:.0}% static transitions, \
             {trend} ({:+.1}/frame); {cuts}; keyframes: {}",
            a.frames,
            a.mean_motion,
            a.static_fraction * 100.0,
            a.brightness_trend,
            keyframes.join("; ")
        ),
        0.92,
        "video-analysis",
    )
}

// ================= document / table / chart understanding =================

#[derive(Clone, Debug)]
pub struct Table {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                cells.push(cur.trim().to_string());
                cur = String::new();
            }
            _ => cur.push(c),
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

/// Parse a markdown pipe table or CSV/TSV text into headers+rows.
pub fn parse_table(text: &str) -> Option<Table> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 2 {
        return None;
    }
    let is_markdown = lines.iter().filter(|l| l.starts_with('|')).count() >= 2;
    let mut parsed: Vec<Vec<String>> = Vec::new();
    for line in &lines {
        if is_markdown {
            if !line.starts_with('|') {
                continue;
            }
            let cells: Vec<String> = line
                .trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect();
            // Separator row: ---, :---, etc.
            if cells
                .iter()
                .all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')))
            {
                continue;
            }
            parsed.push(cells);
        } else if line.contains('\t') {
            parsed.push(line.split('\t').map(|c| c.trim().to_string()).collect());
        } else {
            parsed.push(split_csv_line(line));
        }
    }
    if parsed.len() < 2 {
        return None;
    }
    let headers = parsed.remove(0);
    if headers.is_empty() || headers.len() > MAX_TABLE_COLS {
        return None;
    }
    let width = headers.len();
    let mut rows: Vec<Vec<String>> = parsed
        .into_iter()
        .map(|mut r| {
            r.resize(width, String::new());
            r.truncate(width);
            r
        })
        .collect();
    rows.truncate(MAX_TABLE_ROWS);
    if rows.is_empty() {
        return None;
    }
    Some(Table { headers, rows })
}

fn parse_number(cell: &str) -> Option<f64> {
    let cleaned: String = cell
        .trim()
        .trim_start_matches('$')
        .trim_end_matches('%')
        .replace(',', "");
    let v: f64 = cleaned.parse().ok()?;
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

fn column_index(table: &Table, question_lower: &str) -> Option<usize> {
    // Header names contained in the question, longest first. For
    // numeric questions ("which city has the largest pop") prefer
    // a candidate column that actually holds numbers over a label
    // column that merely appears in the phrasing.
    let mut candidates: Vec<usize> = table
        .headers
        .iter()
        .enumerate()
        .filter(|(_, h)| {
            let hl = h.to_lowercase();
            hl.len() >= 2 && question_lower.contains(&hl)
        })
        .map(|(i, _)| i)
        .collect();
    candidates.sort_by_key(|&i| std::cmp::Reverse(table.headers[i].len()));
    let numeric_question = [
        "sum", "total", "average", "mean", "median", "max", "min", "highest", "lowest", "largest",
        "smallest", "most", "least", "count", "sort", "rank", "top",
    ]
    .iter()
    .any(|k| question_lower.contains(k));
    if numeric_question {
        if let Some(&i) = candidates
            .iter()
            .find(|&&i| !numeric_column(table, i).is_empty())
        {
            return Some(i);
        }
    }
    candidates.first().copied()
}

fn numeric_column(table: &Table, col: usize) -> Vec<(usize, f64)> {
    table
        .rows
        .iter()
        .enumerate()
        .filter_map(|(i, r)| parse_number(&r[col]).map(|v| (i, v)))
        .collect()
}

/// Exact table QA over markdown/CSV: counts, aggregates, argmax,
/// lookup by row key, filtered counts, ranking, column listing.
/// Unrecognized questions decline (fail upward), never guess.
pub fn table_qa(table: &Table, question: &str) -> Option<String> {
    let q = question.to_lowercase();
    let q = q.trim().trim_end_matches('?');
    if q.contains("how many rows") || q.contains("number of rows") || q == "rows" {
        return Some(format!("{} rows", table.rows.len()));
    }
    if q.contains("how many columns") || q.contains("number of columns") {
        return Some(format!(
            "{} columns: {}",
            table.headers.len(),
            table.headers.join(", ")
        ));
    }
    let col = column_index(table, q)?;
    let header = &table.headers[col];
    let nums = numeric_column(table, col);
    // Filtered count: "count where score > 80" (also how many ...).
    if q.contains("count") || q.contains("how many") {
        for op in [">=", "<=", ">", "<", "="] {
            if let Some(pos) = q.find(op) {
                if let Ok(target) = q[pos + op.len()..].trim().parse::<f64>() {
                    let count = nums
                        .iter()
                        .filter(|(_, v)| match op {
                            ">=" => *v >= target,
                            "<=" => *v <= target,
                            ">" => *v > target,
                            "<" => *v < target,
                            _ => (*v - target).abs() < 1e-9,
                        })
                        .count();
                    return Some(format!(
                        "{count} of {} rows have {header} {op} {}",
                        table.rows.len(),
                        fmt_num(target)
                    ));
                }
            }
        }
    }
    if !nums.is_empty() {
        let values: Vec<f64> = nums.iter().map(|(_, v)| *v).collect();
        if q.contains("sum") || q.contains("total") {
            return Some(format!(
                "sum of {header} = {}",
                fmt_num(values.iter().sum())
            ));
        }
        if q.contains("average") || q.contains("mean") {
            return Some(format!(
                "average {header} = {}",
                fmt_num(values.iter().sum::<f64>() / values.len() as f64)
            ));
        }
        if q.contains("median") {
            let mut v = values.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = v.len() / 2;
            let median = if v.len() % 2 == 1 {
                v[mid]
            } else {
                (v[mid - 1] + v[mid]) / 2.0
            };
            return Some(format!("median {header} = {}", fmt_num(median)));
        }
        let wants_max = q.contains("max")
            || q.contains("highest")
            || q.contains("largest")
            || q.contains("most")
            || q.contains("top");
        let wants_min = q.contains("min")
            || q.contains("lowest")
            || q.contains("smallest")
            || q.contains("least");
        if q.contains("sort") || q.contains("rank") {
            let mut ranked = nums.clone();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let list = ranked
                .iter()
                .take(10)
                .map(|(i, v)| format!("{} ({})", table.rows[*i][0], fmt_num(*v)))
                .collect::<Vec<_>>()
                .join(", ");
            return Some(format!("ranked by {header} descending: {list}"));
        }
        if wants_max || wants_min {
            let (row, value) = if wants_max {
                nums.iter()
                    .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            } else {
                nums.iter()
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            }?;
            if q.contains("which") || q.contains("who") || q.contains("what row") {
                return Some(format!(
                    "{} has the {} {header}: {}",
                    table.rows[*row][0],
                    if wants_max { "highest" } else { "lowest" },
                    fmt_num(*value)
                ));
            }
            return Some(format!(
                "{} {header} = {} ({})",
                if wants_max { "maximum" } else { "minimum" },
                fmt_num(*value),
                table.rows[*row][0]
            ));
        }
    }
    if q.contains("list") {
        let list = table
            .rows
            .iter()
            .take(50)
            .map(|r| r[col].clone())
            .collect::<Vec<_>>()
            .join(", ");
        return Some(format!("{header}: {list}"));
    }
    // Lookup: "what is the score for Alice" / "score of Alice" —
    // find a row whose non-target cell matches the trailing phrase.
    for marker in [" for ", " of ", " where "] {
        if let Some(pos) = q.rfind(marker) {
            let key = q[pos + marker.len()..].trim();
            if key.len() >= 2 {
                for row in &table.rows {
                    for (ci, cell) in row.iter().enumerate() {
                        if ci != col && cell.to_lowercase() == key {
                            return Some(format!("{} for {} = {}", header, cell, row[col]));
                        }
                    }
                }
                // key=value form against any column.
                if let Some((k, v)) = key.split_once('=') {
                    let (k, v) = (k.trim(), v.trim());
                    if let Some(kcol) = table.headers.iter().position(|h| h.to_lowercase() == k) {
                        for row in &table.rows {
                            if row[kcol].to_lowercase() == v {
                                return Some(format!(
                                    "{header} where {} = {} is {}",
                                    table.headers[kcol], row[kcol], row[col]
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn table_profile(table: &Table) -> String {
    let mut parts = vec![format!(
        "{} rows x {} columns ({})",
        table.rows.len(),
        table.headers.len(),
        table.headers.join(", ")
    )];
    for (ci, header) in table.headers.iter().enumerate() {
        let nums = numeric_column(table, ci);
        let missing = table
            .rows
            .iter()
            .filter(|r| r[ci].trim().is_empty())
            .count();
        if nums.len() * 2 >= table.rows.len() && !nums.is_empty() {
            let values: Vec<f64> = nums.iter().map(|(_, v)| *v).collect();
            let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
            let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            parts.push(format!(
                "{header}: numeric, min {}, max {}, mean {}, {missing} missing",
                fmt_num(min),
                fmt_num(max),
                fmt_num(mean)
            ));
        } else {
            let distinct: std::collections::HashSet<&str> =
                table.rows.iter().map(|r| r[ci].as_str()).collect();
            parts.push(format!(
                "{header}: text, {} distinct, {missing} missing",
                distinct.len()
            ));
        }
    }
    parts.join("; ")
}

fn table_answer(payload: &str, profile_only: bool) -> Option<MultimodalAnswer> {
    if profile_only {
        let text = decode_text_payload(payload)?;
        let table = parse_table(&text)?;
        return ans(table_profile(&table), 0.98, "table-qa");
    }
    // "<question> ||| <table>" (either order: the side containing
    // newlines is the table).
    let (a, b) = payload.split_once("|||")?;
    let (question, table_text) = if a.contains('\n') || a.contains("\\n") {
        (b.trim(), a)
    } else {
        (a.trim(), b)
    };
    let text = decode_text_payload(table_text)?;
    let table = parse_table(&text)?;
    let answer = table_qa(&table, question)?;
    ans(answer, 0.98, "table-qa")
}

/// Extract a labelled numeric series from an ASCII bar chart
/// (`label | #### 42` / `label: ***`), an SVG bar chart
/// (rect heights + text labels), or a two-column table.
pub fn extract_chart_series(text: &str) -> Option<Vec<(String, f64)>> {
    let mut series: Vec<(String, f64)> = Vec::new();
    if text.contains("<svg") || text.contains("<rect") {
        // Pair each rect height with the nearest preceding text label.
        let mut label = String::new();
        for chunk in text.split('<') {
            if let Some(rest) = chunk.strip_prefix("text") {
                if let Some((_, content)) = rest.split_once('>') {
                    let content = content.trim();
                    if !content.is_empty() && parse_number(content).is_none() {
                        label = content.to_string();
                    }
                }
            } else if chunk.starts_with("rect") {
                if let Some(hpos) = chunk.find("height=\"") {
                    let rest = &chunk[hpos + 8..];
                    if let Some(end) = rest.find('"') {
                        if let Ok(h) = rest[..end].parse::<f64>() {
                            if !label.is_empty() {
                                series.push((label.clone(), h));
                            }
                        }
                    }
                }
            }
        }
        if series.len() >= 2 {
            return Some(series);
        }
        series.clear();
    }
    for line in text.lines() {
        let line = line.trim();
        let bar_count = line
            .chars()
            .filter(|c| matches!(c, '#' | '*' | '█' | '▓' | '▒' | '='))
            .count();
        if bar_count >= 1 && (line.contains('|') || line.contains(':')) {
            let (label_part, rest) = if let Some((l, r)) = line.split_once('|') {
                (l, r)
            } else {
                line.split_once(':')?
            };
            let label = label_part.trim().to_string();
            if label.is_empty() {
                continue;
            }
            // Trailing number wins over bar length when present.
            let trailing = rest.split_whitespace().last().and_then(parse_number);
            series.push((label, trailing.unwrap_or(bar_count as f64)));
        }
    }
    if series.len() >= 2 {
        return Some(series);
    }
    // Two-column table fallback: first numeric column is the series.
    let table = parse_table(text)?;
    for ci in 1..table.headers.len() {
        let nums = numeric_column(&table, ci);
        if nums.len() == table.rows.len() && nums.len() >= 2 {
            return Some(
                nums.iter()
                    .map(|(i, v)| (table.rows[*i][0].clone(), *v))
                    .collect(),
            );
        }
    }
    None
}

fn chart_answer(payload: &str) -> Option<MultimodalAnswer> {
    let text = decode_text_payload(payload)?;
    let series = extract_chart_series(&text)?;
    let values: Vec<f64> = series.iter().map(|(_, v)| *v).collect();
    let (max_i, max_v) = series
        .iter()
        .enumerate()
        .max_by(|a, b| {
            a.1 .1
                .partial_cmp(&b.1 .1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, (_, v))| (i, *v))?;
    let (min_i, min_v) = series
        .iter()
        .enumerate()
        .min_by(|a, b| {
            a.1 .1
                .partial_cmp(&b.1 .1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, (_, v))| (i, *v))?;
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let n = values.len() as f64;
    let mx = (n - 1.0) / 2.0;
    let denom: f64 = (0..values.len()).map(|i| (i as f64 - mx).powi(2)).sum();
    let slope = if denom > 0.0 {
        values
            .iter()
            .enumerate()
            .map(|(i, v)| (i as f64 - mx) * (v - mean))
            .sum::<f64>()
            / denom
    } else {
        0.0
    };
    let trend = if values.windows(2).all(|w| w[1] >= w[0]) {
        "monotonically increasing"
    } else if values.windows(2).all(|w| w[1] <= w[0]) {
        "monotonically decreasing"
    } else if slope > 0.0 {
        "trending up overall"
    } else if slope < 0.0 {
        "trending down overall"
    } else {
        "flat overall"
    };
    let list = series
        .iter()
        .map(|(l, v)| format!("{l}={}", fmt_num(*v)))
        .collect::<Vec<_>>()
        .join(", ");
    ans(
        format!(
            "chart series ({} points): {list}; max {} = {}, min {} = {}, mean {}, {trend} (slope {}/step)",
            series.len(),
            series[max_i].0,
            fmt_num(max_v),
            series[min_i].0,
            fmt_num(min_v),
            fmt_num(mean),
            fmt_num(slope)
        ),
        0.95,
        "chart-extract",
    )
}

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "what", "which", "who", "when", "where", "how",
    "does", "did", "do", "in", "on", "of", "to", "for", "and", "or", "it", "this", "that", "with",
    "as", "at", "by", "from",
];

fn content_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3 && !STOPWORDS.contains(w))
        .map(|w| w.to_string())
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?') {
            let s = cur.trim().to_string();
            if s.len() > 10 {
                out.push(s);
            }
            cur.clear();
        }
    }
    let s = cur.trim().to_string();
    if s.len() > 10 {
        out.push(s);
    }
    out
}

/// Document understanding: markdown outline, extractive QA
/// (best-overlap sentence, quoted verbatim), extractive summary
/// (top TF-scored sentences in original order).
fn document_answer(payload: &str, mode: &str) -> Option<MultimodalAnswer> {
    if mode == "qa" {
        let (a, b) = payload.split_once("|||")?;
        let (question, doc) = if a.len() > b.len() {
            (b.trim(), a)
        } else {
            (a.trim(), b)
        };
        let text = decode_text_payload(doc)?;
        let qwords: std::collections::HashSet<String> =
            content_words(question).into_iter().collect();
        if qwords.is_empty() {
            return None;
        }
        let sentences = split_sentences(&text);
        let (best, score) = sentences
            .iter()
            .map(|s| {
                let words: std::collections::HashSet<String> =
                    content_words(s).into_iter().collect();
                (s, qwords.intersection(&words).count())
            })
            .max_by_key(|(_, score)| *score)?;
        if score == 0 {
            return None; // no evidence in the document: decline
        }
        let conf = (0.80 + 0.15 * (score as f32 / qwords.len() as f32)).min(0.95);
        return ans(
            format!("According to the document: \"{best}\""),
            conf,
            "document-qa",
        );
    }
    let text = decode_text_payload(payload)?;
    if mode == "outline" {
        let mut headings: Vec<String> = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if let Some(h) = line.strip_prefix('#') {
                let level = 1 + h.chars().take_while(|c| *c == '#').count();
                let title = h.trim_start_matches('#').trim();
                if !title.is_empty() {
                    headings.push(format!("{}{}", "  ".repeat(level - 1), title));
                }
            } else if line.len() >= 4
                && line.chars().any(|c| c.is_alphabetic())
                && line == line.to_uppercase()
                && !line.contains('.')
            {
                headings.push(line.to_string());
            }
        }
        let words = text.split_whitespace().count();
        if headings.is_empty() {
            return ans(
                format!("No headings found; document is {words} words of body text."),
                0.88,
                "document-qa",
            );
        }
        return ans(
            format!("Document outline ({words} words):\n{}", headings.join("\n")),
            0.92,
            "document-qa",
        );
    }
    // Extractive summary.
    let sentences = split_sentences(&text);
    if sentences.len() < 2 {
        return None;
    }
    let mut tf: HashMap<String, usize> = HashMap::new();
    for w in content_words(&text) {
        *tf.entry(w).or_insert(0) += 1;
    }
    let mut scored: Vec<(usize, f64)> = sentences
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let words = content_words(s);
            let score = words
                .iter()
                .map(|w| *tf.get(w).unwrap_or(&0) as f64)
                .sum::<f64>()
                / (words.len().max(1) as f64).sqrt();
            (i, score)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut top: Vec<usize> = scored.iter().take(3).map(|(i, _)| *i).collect();
    top.sort_unstable();
    let summary = top
        .iter()
        .map(|i| sentences[*i].as_str())
        .collect::<Vec<_>>()
        .join(" ");
    ans(
        format!("Extractive summary: {summary}"),
        0.85,
        "document-qa",
    )
}

// ================= dispatch =================

/// Explicit-shape dispatch. None = decline / escalate. Shapes:
///   image stats:|image caption:|caption image:|image hash: <b64|data:|file:>
///   ocr:|ocr image: <...>
///   audio analyze:|audio analysis:|transcribe: <wav b64|data:|file:>
///   video analyze:|video frames: <frame> ||| <frame> ||| ...
///   table qa: <question> ||| <csv/markdown>
///   table profile: <csv/markdown>
///   chart data:|chart extract: <ascii/svg/table chart>
///   document qa: <question> ||| <text>
///   document outline:|document summary: <text>
///   pseudo multimodal: (capability/limit listing)
pub fn answer(q: &str) -> Option<MultimodalAnswer> {
    let q = q.trim();
    if q.is_empty() {
        return None;
    }
    if let Some(p) = strip_prefix(q, &["pseudo multimodal:", "multimodal pseudo:"]) {
        let _ = p;
        return ans(
            "Pseudo multimodal (deterministic, no vision/ASR model): image stats:/image caption:/image hash: \
             and ocr: over base64/data-URL/file: PGM/PPM/BMP/PNG/JPEG; audio analyze:/transcribe: over WAV \
             (pitch/VAD/tempo/segments, no words); video analyze: over |||-separated frames (scene cuts/motion); \
             table qa:/table profile:/chart data:/document qa:/document outline:/document summary: over CSV/markdown/text. \
             OCR-lite is 5x7 template matching; captions are statistical scaffolds."
                .into(),
            0.98,
            "image-stats",
        );
    }
    if let Some(p) = strip_prefix(
        q,
        &[
            "image stats:",
            "image statistics:",
            "analyze image:",
            "image analyze:",
        ],
    ) {
        return image_answer(p, "stats");
    }
    if let Some(p) = strip_prefix(q, &["image caption:", "caption image:", "caption:"]) {
        return image_answer(p, "caption");
    }
    if let Some(p) = strip_prefix(q, &["image hash:", "hash image:"]) {
        return image_answer(p, "hash");
    }
    if let Some(p) = strip_prefix(q, &["ocr image:", "ocr:"]) {
        return ocr_answer(p);
    }
    if let Some(p) = strip_prefix(q, &["audio analyze:", "audio analysis:", "analyze audio:"]) {
        return audio_answer(p, false);
    }
    if let Some(p) = strip_prefix(q, &["transcribe audio:", "transcribe:"]) {
        return audio_answer(p, true);
    }
    if let Some(p) = strip_prefix(
        q,
        &[
            "video analyze:",
            "video analysis:",
            "video frames:",
            "analyze video:",
        ],
    ) {
        return video_answer(p);
    }
    if let Some(p) = strip_prefix(q, &["table qa:", "table question:"]) {
        return table_answer(p, false);
    }
    if let Some(p) = strip_prefix(q, &["table profile:", "profile table:"]) {
        return table_answer(p, true);
    }
    if let Some(p) = strip_prefix(q, &["chart data:", "chart extract:", "extract chart:"]) {
        return chart_answer(p);
    }
    if let Some(p) = strip_prefix(q, &["document qa:", "doc qa:"]) {
        return document_answer(p, "qa");
    }
    if let Some(p) = strip_prefix(q, &["document outline:", "doc outline:"]) {
        return document_answer(p, "outline");
    }
    if let Some(p) = strip_prefix(
        q,
        &["document summary:", "doc summary:", "summarize document:"],
    ) {
        return document_answer(p, "summary");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b64(bytes: &[u8]) -> String {
        const ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let n = chunk.len();
            let acc = ((chunk[0] as u32) << 16)
                | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
                | (*chunk.get(2).unwrap_or(&0) as u32);
            out.push(ALPHA[(acc >> 18) as usize & 63] as char);
            out.push(ALPHA[(acc >> 12) as usize & 63] as char);
            out.push(if n > 1 {
                ALPHA[(acc >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if n > 2 {
                ALPHA[acc as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }

    /// Render text lines with the 5x7 template font at `scale`,
    /// black on white (or inverted), as binary PGM bytes.
    fn render_text_pgm(lines: &[&str], scale: usize, invert: bool) -> Vec<u8> {
        let cols = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let w = (cols * 6 + 1) * scale;
        let h = (lines.len() * 9 + 1) * scale;
        let (bg, fg) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
        let mut px = vec![bg; w * h];
        for (li, line) in lines.iter().enumerate() {
            for (ci, ch) in line.chars().enumerate() {
                if ch == ' ' {
                    continue;
                }
                let glyph = GLYPHS.iter().find(|(c, _)| *c == ch).unwrap().1;
                for (gy, row) in glyph.iter().enumerate() {
                    for (gx, bit) in row.bytes().enumerate() {
                        if bit != b'1' {
                            continue;
                        }
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let x = (ci * 6 + 1 + gx) * scale + dx;
                                let y = (li * 9 + 1 + gy) * scale + dy;
                                px[y * w + x] = fg;
                            }
                        }
                    }
                }
            }
        }
        let mut out = format!("P5\n{w} {h}\n255\n").into_bytes();
        out.extend_from_slice(&px);
        out
    }

    fn ppm(w: usize, h: usize, fill: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for y in 0..h {
            for x in 0..w {
                out.extend_from_slice(&fill(x, y));
            }
        }
        out
    }

    fn wav_pcm16(samples: &[f32], rate: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let data_len = (samples.len() * 2) as u32;
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        out
    }

    #[test]
    fn mechanisms_and_declines() {
        assert_eq!(MECHANISMS.len(), 8);
        assert!(resident_bytes() < 64 * 1024);
        assert!(answer("what is the capital of France?").is_none());
        assert!(answer("image stats: not-base64!!!").is_none());
        assert!(answer("ocr: aGVsbG8=").is_none()); // "hello", not an image
        assert!(answer("table qa: sum of score ||| only,header").is_none());
        let help = answer("pseudo multimodal:").unwrap();
        assert!(help.text.contains("no vision/ASR model"), "{}", help.text);
    }

    #[test]
    fn image_stats_caption_hash_known_answer() {
        // Left half red, right half blue, 16x8.
        let bytes = ppm(16, 8, |x, _| if x < 8 { [255, 0, 0] } else { [0, 0, 255] });
        let q = format!("image stats: {}", b64(&bytes));
        let a = answer(&q).unwrap();
        assert_eq!(a.mechanism, "image-stats");
        assert!(a.text.contains("16x8 image"), "{}", a.text);
        assert!(a.text.contains("red rgb(255,0,0) 50.0%"), "{}", a.text);
        assert!(a.text.contains("blue rgb(0,0,255) 50.0%"), "{}", a.text);
        // Two luminance levels (red ~76, blue ~29), equal halves: 1 bit.
        let img = decode_image(&bytes).unwrap();
        let st = image_stats(&img);
        assert!((st.entropy_bits - 1.0).abs() < 0.01, "{}", st.entropy_bits);
        assert!(st.edge_density > 0.0 && st.edge_density < 0.3);
        // Identical image hashes identically; inverted differs.
        let inv = ppm(
            16,
            8,
            |x, _| if x < 8 { [0, 255, 255] } else { [255, 255, 0] },
        );
        let st_inv = image_stats(&decode_image(&inv).unwrap());
        assert_eq!(st.ahash, image_stats(&img).ahash);
        assert_ne!(st.ahash, st_inv.ahash);
        let cap = answer(&format!(
            "image caption: data:image/x-portable-pixmap;base64,{}",
            b64(&bytes)
        ))
        .unwrap();
        assert_eq!(cap.mechanism, "image-caption-scaffold");
        assert!(cap.text.contains("landscape 16x8"), "{}", cap.text);
        assert!(cap.text.contains("no vision model"), "{}", cap.text);
        let hash = answer(&format!("image hash: {}", b64(&bytes))).unwrap();
        assert!(
            hash.text.contains(&format!("aHash {:016x}", st.ahash)),
            "{}",
            hash.text
        );
    }

    #[test]
    fn bmp_and_pgm_ascii_decode() {
        // 2x2 24bpp BMP, bottom-up: top row red/green, bottom blue/white.
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[10] = 54;
        bmp[14] = 40;
        bmp[18] = 2;
        bmp[22] = 2;
        bmp[26] = 1;
        bmp[28] = 24;
        // Bottom row first (BGR) + 2 pad bytes: blue, white.
        bmp[54..62].copy_from_slice(&[255, 0, 0, 255, 255, 255, 0, 0]);
        // Top row: red, green.
        bmp[62..70].copy_from_slice(&[0, 0, 255, 0, 255, 0, 0, 0]);
        let img = decode_image(&bmp).unwrap();
        assert_eq!(img.rgb[0], [255, 0, 0]);
        assert_eq!(img.rgb[1], [0, 255, 0]);
        assert_eq!(img.rgb[2], [0, 0, 255]);
        assert_eq!(img.rgb[3], [255, 255, 255]);
        // ASCII PGM with comment and maxval scaling.
        let pgm = b"P2\n# comment\n2 1\n15\n0 15\n";
        let img = decode_image(pgm).unwrap();
        assert_eq!(img.rgb, vec![[0, 0, 0], [255, 255, 255]]);
    }

    #[test]
    fn ocr_lite_known_answers() {
        for (lines, scale, invert) in [
            (vec!["HELLO 123"], 2usize, false),
            (vec!["STANBEYOND", "OCR 42."], 3, false),
            (vec!["HELLO 123"], 2, true),
            (vec!["A+B=42%"], 4, false),
        ] {
            let bytes = render_text_pgm(&lines, scale, invert);
            let a = answer(&format!("ocr: {}", b64(&bytes))).unwrap();
            assert_eq!(a.mechanism, "ocr-lite");
            for line in &lines {
                assert!(a.text.contains(line), "want {line:?} in {:?}", a.text);
            }
            assert!(a.confidence > 0.9, "{} conf {}", a.text, a.confidence);
        }
        // Salt noise: isolated pixels must not become glyphs.
        let mut bytes = render_text_pgm(&["HI"], 3, false);
        let header_len = bytes.len() - (13 * 3) * (10 * 3);
        for i in [0usize, 5, 40, 200] {
            bytes[header_len + i] = 0;
        }
        let img = decode_image(&bytes).unwrap();
        let r = ocr_lite(&img).unwrap();
        assert_eq!(r.text, "HI", "score {}", r.mean_score);
    }

    #[test]
    fn template_scoring_cpu_gpu_parity() {
        // Exact 'A' cell scores 1.0 for A and less for everything else,
        // identically on the CPU reference and the gpu_pseudo dispatch.
        let cell = glyph_template(0);
        let cpu = cpu_template_scores(&cell);
        let (disp, backend) = template_scores(&cell);
        assert!(["cpu", "gpu", "cpu (gpu fallback)"].contains(&backend));
        assert!((cpu[0] - 1.0).abs() < 1e-6);
        for (c, d) in cpu.iter().zip(&disp) {
            assert!((c - d).abs() < 1e-4, "cpu {c} vs dispatch {d} ({backend})");
        }
        assert!(cpu[1..].iter().all(|s| *s < cpu[0]));
    }

    #[test]
    fn audio_pitch_vad_tempo_known_answers() {
        let sr = 16000u32;
        // 0.5 s silence, 1 s 440 Hz sine, 0.5 s silence.
        let mut samples = vec![0.0f32; sr as usize / 2];
        for i in 0..sr as usize {
            samples.push(0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin());
        }
        samples.extend(vec![0.0f32; sr as usize / 2]);
        let a = answer(&format!("audio analyze: {}", b64(&wav_pcm16(&samples, sr)))).unwrap();
        assert_eq!(a.mechanism, "audio-analysis");
        assert!(a.text.contains("2.00s audio at 16000 Hz"), "{}", a.text);
        assert!(a.text.contains("440"), "{}", a.text);
        assert!(a.text.contains("A4"), "{}", a.text);
        let (pcm, rate) = decode_wav(&wav_pcm16(&samples, sr)).unwrap();
        let analysis = analyze_audio(&pcm, rate).unwrap();
        assert_eq!(analysis.segments.len(), 1, "{:?}", analysis.segments);
        assert!((analysis.segments[0].start_s - 0.5).abs() < 0.1);
        assert!((analysis.median_pitch_hz.unwrap() - 440.0).abs() < 5.0);
        assert!(analysis.silence_fraction > 0.4);
        // Transcribe shape is honest about having no ASR.
        let t = answer(&format!("transcribe: {}", b64(&wav_pcm16(&samples, sr)))).unwrap();
        assert!(t.text.contains("No ASR model"), "{}", t.text);
        // Click track at 120 BPM (click every 0.5 s) for 4 s.
        let mut clicks = vec![0.0f32; sr as usize * 4];
        for k in 0..8 {
            let at = k * sr as usize / 2;
            for j in 0..80 {
                clicks[at + j] = 0.9 * (1.0 - j as f32 / 80.0);
            }
        }
        let analysis = analyze_audio(&clicks, sr).unwrap();
        let bpm = analysis.tempo_bpm.expect("tempo");
        assert!((bpm - 120.0).abs() < 6.0, "bpm {bpm}");
        // PCM8 fallback decoder.
        let mut wav8 = wav_pcm16(&[0.0; 4], sr);
        wav8[34] = 8; // bits per sample
        assert!(decode_wav(&wav8).is_some());
    }

    #[test]
    fn video_scene_cuts_known_answer() {
        // 4 dark frames, 4 bright frames, 4 dark frames (8x8 PPM).
        let dark = b64(&ppm(8, 8, |_, _| [10, 10, 10]));
        let bright = b64(&ppm(8, 8, |_, _| [240, 240, 240]));
        let frames = [
            &dark, &dark, &dark, &dark, &bright, &bright, &bright, &bright, &dark, &dark,
        ];
        let payload = frames
            .iter()
            .map(|f| f.as_str())
            .collect::<Vec<_>>()
            .join(" ||| ");
        let a = answer(&format!("video analyze: {payload}")).unwrap();
        assert_eq!(a.mechanism, "video-analysis");
        assert!(a.text.contains("10 frames"), "{}", a.text);
        assert!(
            a.text.contains("scene cut(s) before frame(s) 5, 9"),
            "{}",
            a.text
        );
        assert!(a.text.contains("frame 5 mostly white"), "{}", a.text);
        // Static sequence: no cuts.
        let still = format!("video frames: {dark} ||| {dark} ||| {dark}");
        let a = answer(&still).unwrap();
        assert!(a.text.contains("no scene cuts"), "{}", a.text);
        assert!(a.text.contains("100% static"), "{}", a.text);
    }

    #[test]
    fn video_aggregate_budgets_cap_frame_amplification() {
        // Each frame is individually legal (2000x2000 = 4 Mpixel, at
        // the per-image cap) but three of them exceed the aggregate
        // pixel budget: declined instead of retaining ~36 MiB+ RGB.
        let big = Image {
            width: 2000,
            height: 2000,
            rgb: vec![[0, 0, 0]; 2000 * 2000],
        };
        assert!(analyze_frames(&[big.clone(), big.clone()]).is_some());
        assert!(analyze_frames(&[big.clone(), big.clone(), big]).is_none());

        // Encoded-total cap fires before any frame is decoded: two
        // individually-legal-size payloads over the aggregate cap.
        let frame = b64(&ppm(8, 8, |_, _| [10, 10, 10]));
        let padded = format!("{frame}{}", "A".repeat(MAX_VIDEO_PAYLOAD_BYTES / 2));
        let payload = format!("{padded} ||| {padded}");
        assert!(video_answer(&payload).is_none());

        // Oversize single payload is rejected pre-decode by length.
        let huge = "A".repeat(MAX_PAYLOAD_BYTES / 3 * 4 + 8);
        assert!(decode_payload(&huge).is_none());
    }

    #[test]
    fn table_qa_known_answers() {
        let csv = "name,score,age\\nAlice,90,30\\nBob,70,25\\nCarol,80,35";
        for (q, want) in [
            ("how many rows", "3 rows"),
            ("how many columns", "3 columns"),
            ("sum of score", "sum of score = 240"),
            ("average score", "average score = 80"),
            ("median age", "median age = 30"),
            (
                "who has the highest score",
                "Alice has the highest score: 90",
            ),
            ("what is the score for Bob", "score for Bob = 70"),
            ("count where score > 75", "2 of 3 rows have score > 75"),
            ("rank by score", "Alice (90), Carol (80), Bob (70)"),
            ("list name", "name: Alice, Bob, Carol"),
        ] {
            let a = answer(&format!("table qa: {q} ||| {csv}"))
                .unwrap_or_else(|| panic!("declined: {q}"));
            assert_eq!(a.mechanism, "table-qa");
            assert!(a.text.contains(want), "{q}: want {want:?} in {:?}", a.text);
        }
        // Markdown table, table-first order.
        let md = "| city | pop |\n|---|---|\n| Oslo | 700 |\n| Bergen | 280 |";
        let a = answer(&format!(
            "table qa: {md} ||| which city has the largest pop"
        ))
        .unwrap();
        assert!(
            a.text.contains("Oslo has the highest pop: 700"),
            "{}",
            a.text
        );
        let p = answer(&format!("table profile: {csv}")).unwrap();
        assert!(p.text.contains("3 rows x 3 columns"), "{}", p.text);
        assert!(
            p.text.contains("score: numeric, min 70, max 90, mean 80"),
            "{}",
            p.text
        );
        // Unrecognized question declines rather than guessing.
        assert!(answer(&format!("table qa: why is the sky blue ||| {csv}")).is_none());
    }

    #[test]
    fn chart_extract_known_answers() {
        let ascii = "apples | ######## 40\npears | ##### 25\nplums | ############ 60";
        let a = answer(&format!("chart data: {ascii}")).unwrap();
        assert_eq!(a.mechanism, "chart-extract");
        assert!(
            a.text.contains("apples=40, pears=25, plums=60"),
            "{}",
            a.text
        );
        assert!(a.text.contains("max plums = 60"), "{}", a.text);
        assert!(a.text.contains("min pears = 25"), "{}", a.text);
        // Bar-length-only extraction, monotonic series.
        let bars = "jan: ##\nfeb: ####\nmar: ######";
        let a = answer(&format!("chart extract: {bars}")).unwrap();
        assert!(a.text.contains("jan=2, feb=4, mar=6"), "{}", a.text);
        assert!(a.text.contains("monotonically increasing"), "{}", a.text);
        // SVG rect heights with text labels.
        let svg = "<svg><text>cats</text><rect height=\"30\"/><text>dogs</text><rect height=\"50\"/></svg>";
        let a = answer(&format!("chart data: {svg}")).unwrap();
        assert!(a.text.contains("cats=30, dogs=50"), "{}", a.text);
        // Two-column table as chart data.
        let a = answer("chart data: month,sales\\njan,10\\nfeb,30").unwrap();
        assert!(a.text.contains("jan=10, feb=30"), "{}", a.text);
    }

    #[test]
    fn document_qa_outline_summary() {
        let doc =
            "# Report\n## Findings\nThe reservoir model retained accuracy on long sequences. \
                   Cats sleep for most of the day in warm places. \
                   The reservoir used a frozen connectome as its recurrent core.";
        let a = answer(&format!(
            "document qa: what did the reservoir model retain ||| {doc}"
        ))
        .unwrap();
        assert_eq!(a.mechanism, "document-qa");
        assert!(
            a.text.contains("retained accuracy on long sequences"),
            "{}",
            a.text
        );
        // No-evidence question declines.
        assert!(answer(&format!(
            "document qa: quantum chromodynamics lattice gauge ||| {doc}"
        ))
        .is_none());
        let o = answer(&format!("document outline: {doc}")).unwrap();
        assert!(o.text.contains("Report"), "{}", o.text);
        assert!(o.text.contains("  Findings"), "{}", o.text);
        let s = answer(&format!("document summary: {doc}")).unwrap();
        assert!(s.text.contains("Extractive summary:"), "{}", s.text);
        assert!(s.text.contains("reservoir"), "{}", s.text);
    }
}
