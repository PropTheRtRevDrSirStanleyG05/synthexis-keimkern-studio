//! Encoder-free multimodal input for the KeimKern core (Stanley,
//! 2026-12-12): seeded library models have native multimodality REMOVED;
//! the core provides multimodality inspired by Gemma 4 12B's unified
//! encoder-free design (docs/gemma4-multimodal-research.md): raw image
//! patches (48x48 RGB) and raw 16 kHz audio chunks (40 ms / 640 samples)
//! are projected directly into the core's hidden embedding space and
//! consumed by the shared Chimera recurrence — no vision/audio encoder
//! tower anywhere.
//!
//! Honest limits: the projection is a seeded ternary basis projection
//! (procedural, like every KeimKern weight) over bounded patch/chunk
//! features, NOT a trained Gemma projector. There is no evidence yet
//! that the core recognizes images or understands speech; media tokens
//! condition Chimera state, and paired-media training is the path to
//! capability. Text-only behavior is unchanged.

use crate::keimkern::{
    basis_trit, generate_streaming, KeimModel, KeimState, SamplingParams, StreamReport,
};

pub const IMAGE_PATCH: usize = 48; // Gemma 4 12B patch size
pub const MAX_IMAGE_PATCHES: usize = 64; // 8x8 grid cap
pub const AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
pub const AUDIO_CHUNK_SAMPLES: usize = 640; // 40 ms
pub const MAX_AUDIO_SECONDS: usize = 30;
pub const MAX_MEDIA_BYTES: usize = 8 * 1024 * 1024;
const IMAGE_SALT: u64 = 0x494d_475f_5052_4f4a; // "IMG_PROJ"
const AUDIO_SALT: u64 = 0x4155_445f_5052_4f4a; // "AUD_PROJ"
const POS_SALT: u64 = 0x504f_535f_5052_4f4a; // "POS_PROJ"

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreModality {
    ImagePatch,
    AudioChunk,
}

#[derive(Debug, Clone)]
pub struct CoreMediaToken {
    pub modality: CoreModality,
    pub embedding: Vec<f32>,
}

fn rms_norm(v: &mut [f32], target_rms: f32) {
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    if rms > 1e-6 {
        let s = target_rms / rms;
        for x in v.iter_mut() {
            *x *= s;
        }
    }
}

/// Seeded ternary projection of a feature vector into hidden space.
/// Deterministic in (seed, salt); no stored weights.
fn project_features(features: &[f32], seed: u64, salt: u64, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; hidden];
    let scale = 1.0 / (features.len().max(1) as f32).sqrt();
    for (j, &f) in features.iter().enumerate() {
        if f == 0.0 {
            continue;
        }
        for c in 0..hidden {
            out[c] += f * basis_trit(seed ^ salt, j % 64, j / 64, c);
        }
    }
    for x in out.iter_mut() {
        *x *= scale;
    }
    out
}

fn modality_offset(seed: u64, salt: u64, hidden: usize) -> Vec<f32> {
    (0..hidden)
        .map(|c| 0.25 * basis_trit(seed ^ salt ^ 0x4d4f_44, 0, 0, c))
        .collect()
}

/// Project image bytes (PNG/JPEG/BMP via the `image` crate) into core
/// media tokens: resize to at most 8x8 patches of 48x48, per-patch
/// features = 8x8 downsampled RGB (192) + channel mean/std (6) + 2D
/// patch position, seeded projection + RMS norm + modality offset.
pub fn project_image_bytes(
    bytes: &[u8],
    seed: u64,
    hidden: usize,
) -> Result<Vec<CoreMediaToken>, String> {
    if bytes.len() > MAX_MEDIA_BYTES {
        return Err(format!("image exceeds {MAX_MEDIA_BYTES} byte cap"));
    }
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("image decode failed: {e}"))?
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    let cols = ((w + IMAGE_PATCH - 1) / IMAGE_PATCH).clamp(1, 8);
    let rows = ((h + IMAGE_PATCH - 1) / IMAGE_PATCH).clamp(1, 8);
    let resized = image::imageops::resize(
        &img,
        (cols * IMAGE_PATCH) as u32,
        (rows * IMAGE_PATCH) as u32,
        image::imageops::FilterType::Triangle,
    );
    let offset = modality_offset(seed, IMAGE_SALT, hidden);
    let mut tokens = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            // 8x8 downsample of the 48x48 patch (6x6 box average).
            let mut features = Vec::with_capacity(192 + 6 + 2);
            let mut sums = [0.0f32; 3];
            let mut sqs = [0.0f32; 3];
            for by in 0..8 {
                for bx in 0..8 {
                    let mut acc = [0.0f32; 3];
                    for dy in 0..6 {
                        for dx in 0..6 {
                            let px = resized.get_pixel(
                                (c * IMAGE_PATCH + bx * 6 + dx) as u32,
                                (r * IMAGE_PATCH + by * 6 + dy) as u32,
                            );
                            for ch in 0..3 {
                                acc[ch] += px[ch] as f32 / 255.0;
                            }
                        }
                    }
                    for ch in 0..3 {
                        let v = acc[ch] / 36.0 * 2.0 - 1.0;
                        features.push(v);
                        sums[ch] += v;
                        sqs[ch] += v * v;
                    }
                }
            }
            for ch in 0..3 {
                let mean = sums[ch] / 64.0;
                let var = (sqs[ch] / 64.0 - mean * mean).max(0.0);
                features.push(mean);
                features.push(var.sqrt());
            }
            features.push(if cols > 1 {
                c as f32 / (cols - 1) as f32 * 2.0 - 1.0
            } else {
                0.0
            });
            features.push(if rows > 1 {
                r as f32 / (rows - 1) as f32 * 2.0 - 1.0
            } else {
                0.0
            });
            let mut emb = project_features(&features, seed, IMAGE_SALT, hidden);
            // 2D position term (Gemma 4 12B adds coordinate information).
            let pos = project_features(&[features[198], features[199]], seed, POS_SALT, hidden);
            for i in 0..hidden {
                emb[i] += 0.5 * pos[i] + offset[i];
            }
            rms_norm(&mut emb, 1.0);
            tokens.push(CoreMediaToken {
                modality: CoreModality::ImagePatch,
                embedding: emb,
            });
        }
    }
    Ok(tokens)
}

/// Decode a WAV file (PCM16 / float32, mono or stereo->mono) to mono
/// f32 PCM. Resampling to 16 kHz is nearest-neighbour (documented
/// limit; no sinc resampler in the core path).
pub fn decode_wav_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut pos = 12usize;
    let (mut fmt_tag, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut data: Option<&[u8]> = None;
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
    let data = data.ok_or("WAV has no data chunk")?;
    if channels == 0 || rate == 0 {
        return Err("WAV missing fmt chunk".into());
    }
    let ch = channels as usize;
    let mut mono = Vec::new();
    match (fmt_tag, bits) {
        (1, 16) => {
            for frame in data.chunks_exact(2 * ch) {
                let mut acc = 0.0;
                for c in 0..ch {
                    acc += i16::from_le_bytes(frame[c * 2..c * 2 + 2].try_into().unwrap()) as f32
                        / 32768.0;
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            for frame in data.chunks_exact(4 * ch) {
                let mut acc = 0.0;
                for c in 0..ch {
                    acc += f32::from_le_bytes(frame[c * 4..c * 4 + 4].try_into().unwrap());
                }
                mono.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV format tag {fmt_tag} bits {bits} (PCM16/float32 only)"
            ))
        }
    }
    if mono.is_empty() {
        return Err("WAV contains no samples".into());
    }
    Ok((mono, rate))
}

/// Project mono PCM into core media tokens: 40 ms / 640-sample chunks
/// at 16 kHz (nearest-neighbour resample if needed), seeded projection
/// of the raw chunk (encoder-free, Gemma 4 12B style) + RMS norm.
pub fn project_audio_pcm(
    samples: &[f32],
    sample_rate_hz: u32,
    seed: u64,
    hidden: usize,
) -> Result<Vec<CoreMediaToken>, String> {
    if samples.is_empty() || sample_rate_hz == 0 {
        return Err("empty audio".into());
    }
    let resampled: Vec<f32> = if sample_rate_hz == AUDIO_SAMPLE_RATE_HZ {
        samples.to_vec()
    } else {
        let n =
            (samples.len() as u64 * AUDIO_SAMPLE_RATE_HZ as u64 / sample_rate_hz as u64) as usize;
        (0..n)
            .map(|i| {
                samples[(i as u64 * sample_rate_hz as u64 / AUDIO_SAMPLE_RATE_HZ as u64) as usize]
            })
            .collect()
    };
    if resampled.len() > AUDIO_SAMPLE_RATE_HZ as usize * MAX_AUDIO_SECONDS {
        return Err(format!("audio exceeds {MAX_AUDIO_SECONDS}s cap"));
    }
    let offset = modality_offset(seed, AUDIO_SALT, hidden);
    let mut tokens = Vec::new();
    for chunk in resampled.chunks(AUDIO_CHUNK_SAMPLES) {
        let mut features = vec![0.0f32; AUDIO_CHUNK_SAMPLES];
        features[..chunk.len()].copy_from_slice(chunk);
        let mut emb = project_features(&features, seed, AUDIO_SALT, hidden);
        for i in 0..hidden {
            emb[i] += offset[i];
        }
        rms_norm(&mut emb, 1.0);
        tokens.push(CoreMediaToken {
            modality: CoreModality::AudioChunk,
            embedding: emb,
        });
    }
    Ok(tokens)
}

pub fn project_audio_bytes(
    bytes: &[u8],
    seed: u64,
    hidden: usize,
) -> Result<Vec<CoreMediaToken>, String> {
    if bytes.len() > MAX_MEDIA_BYTES {
        return Err(format!("audio exceeds {MAX_MEDIA_BYTES} byte cap"));
    }
    let (pcm, rate) = decode_wav_mono(bytes)?;
    project_audio_pcm(&pcm, rate, seed, hidden)
}

/// Minimal base64 decoder for API data URLs (std-only).
pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    fn val(b: u8) -> Result<u32, String> {
        match b {
            b'A'..=b'Z' => Ok((b - b'A') as u32),
            b'a'..=b'z' => Ok((b - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((b - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte {b}")),
        }
    }
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for quad in clean.chunks(4) {
        if quad.len() < 2 {
            return Err("truncated base64".into());
        }
        let pad = quad.iter().filter(|&&b| b == b'=').count() + (4 - quad.len());
        let mut acc = 0u32;
        for i in 0..4 {
            acc <<= 6;
            if i < quad.len() && quad[i] != b'=' {
                acc |= val(quad[i])?;
            }
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    Ok(out)
}

/// Feed media tokens into Chimera state, then generate from the text
/// prompt with the existing streaming path. Media conditioning
/// persists in state across turns (constant bytes).
pub fn generate_with_media<F: FnMut(&str) -> bool>(
    model: &KeimModel,
    state: &mut KeimState,
    role: Option<usize>,
    media: &[CoreMediaToken],
    prompt: &str,
    params: &SamplingParams,
    on_piece: F,
) -> StreamReport {
    for tok in media {
        model.step_embedding(state, &tok.embedding);
    }
    generate_streaming(model, state, role, prompt, params, on_piece)
}

/// GUI panel (Procedural core tab): load image/audio file, project,
/// show token accounting, generate conditioned on media + prompt.
/// State lives in the panel struct; model/session come from the app's
/// chat session so media conditioning shares Chimera state with chat.
#[derive(Default)]
pub struct CoreMultimodalPanel {
    pub media_path: String,
    pub prompt: String,
    pub status: String,
    pub output: String,
    pub media_tokens: usize,
}

pub fn core_multimodal_panel(
    ui: &mut eframe::egui::Ui,
    panel: &mut CoreMultimodalPanel,
    session: &std::sync::Arc<std::sync::Mutex<Option<(KeimModel, KeimState)>>>,
    role: usize,
) {
    ui.heading("Core multimodality · encoder-free (Gemma 4 12B-inspired)");
    ui.label(
        "Seeded library models carry no native multimodality; the core projects raw \
         48x48 image patches and 40 ms audio chunks directly into Chimera hidden space. \
         Projection is seeded/procedural, not trained — media conditions state; recognition \
         is not claimed. Load a checkpoint in the chat panel first.",
    );
    ui.horizontal(|ui| {
        ui.label("Media file (PNG/JPEG/BMP/WAV):");
        ui.text_edit_singleline(&mut panel.media_path);
    });
    ui.horizontal(|ui| {
        ui.label("Prompt:");
        ui.text_edit_singleline(&mut panel.prompt);
    });
    if ui.button("Project media + generate").clicked() {
        panel.output.clear();
        match std::fs::read(panel.media_path.trim()) {
            Ok(bytes) => {
                let is_wav = bytes.len() >= 12 && &bytes[0..4] == b"RIFF";
                let mut guard = match session.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        panel.status = "session lock poisoned".into();
                        return;
                    }
                };
                match guard.as_mut() {
                    Some((model, state)) => {
                        let projected = if is_wav {
                            project_audio_bytes(&bytes, model.cfg.seed, model.cfg.hidden)
                        } else {
                            project_image_bytes(&bytes, model.cfg.seed, model.cfg.hidden)
                        };
                        match projected {
                            Ok(tokens) => {
                                panel.media_tokens = tokens.len();
                                let params = SamplingParams {
                                    max_tokens: 64,
                                    ..SamplingParams::default()
                                };
                                let prompt = if panel.prompt.trim().is_empty() {
                                    "User: Describe this.\nAssistant: ".to_string()
                                } else {
                                    format!("User: {}\nAssistant: ", panel.prompt.trim())
                                };
                                let mut out = String::new();
                                let report = generate_with_media(
                                    model,
                                    state,
                                    Some(role),
                                    &tokens,
                                    &prompt,
                                    &params,
                                    |piece| {
                                        out.push_str(piece);
                                        true
                                    },
                                );
                                panel.output = out;
                                panel.status = format!(
                                    "{} media tokens -> hidden {}; generated {} tokens at {:.1} tok/s; state {} B/agent",
                                    tokens.len(),
                                    model.cfg.hidden,
                                    report.tokens,
                                    report.tok_per_sec,
                                    report.state_bytes
                                );
                            }
                            Err(e) => panel.status = format!("projection failed: {e}"),
                        }
                    }
                    None => panel.status = "load a checkpoint in the chat panel first".into(),
                }
            }
            Err(e) => panel.status = format!("could not read media file: {e}"),
        }
    }
    if !panel.status.is_empty() {
        ui.monospace(&panel.status);
    }
    if !panel.output.is_empty() {
        ui.separator();
        ui.label(&panel.output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keimkern::{train_tokenizer, KeimConfig, ROLE_CHAT};

    fn fixture_png() -> Vec<u8> {
        let mut img = image::RgbImage::new(96, 48);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([(x * 2) as u8, (y * 5) as u8, 128]);
        }
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    fn fixture_wav() -> Vec<u8> {
        // 0.1 s of 440 Hz sine, PCM16 mono 16 kHz.
        let n = 1600usize;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + (n * 2) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16_000u32.to_le_bytes());
        out.extend_from_slice(&32_000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&((n * 2) as u32).to_le_bytes());
        for i in 0..n {
            let s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin();
            out.extend_from_slice(&((s * 16000.0) as i16).to_le_bytes());
        }
        out
    }

    #[test]
    fn image_projection_shape_and_determinism() {
        let png = fixture_png();
        let a = project_image_bytes(&png, 42, 192).unwrap();
        let b = project_image_bytes(&png, 42, 192).unwrap();
        assert_eq!(a.len(), 2); // 96x48 -> 2x1 patches
        assert!(a.iter().all(|t| t.embedding.len() == 192));
        assert_eq!(a[0].embedding, b[0].embedding);
        assert!(a[0].embedding.iter().all(|x| x.is_finite()));
        let rms = (a[0].embedding.iter().map(|x| x * x).sum::<f32>() / 192.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4);
    }

    #[test]
    fn audio_projection_chunks() {
        let wav = fixture_wav();
        let tokens = project_audio_bytes(&wav, 42, 192).unwrap();
        assert_eq!(tokens.len(), 3); // ceil(1600/640)
        assert!(tokens
            .iter()
            .all(|t| t.modality == CoreModality::AudioChunk));
        assert!(project_audio_bytes(b"not wav", 42, 192).is_err());
    }

    #[test]
    fn base64_roundtrip() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8").unwrap(), b"hello");
        assert!(base64_decode("!!!").is_err());
    }

    #[test]
    fn media_conditions_core_generation() {
        let tok = train_tokenizer("User: Describe this. Assistant: It is a test. ", 256).unwrap();
        let mut cfg = KeimConfig::default();
        cfg.vocab = tok.vocabulary().len();
        cfg.hidden = 64;
        let mut model = KeimModel::new(cfg);
        model.tokenizer = Some(tok);
        let media = project_image_bytes(&fixture_png(), model.cfg.seed, model.cfg.hidden).unwrap();
        let mut state = model.new_state(ROLE_CHAT);
        let params = SamplingParams {
            max_tokens: 8,
            temperature: 0.0,
            ..Default::default()
        };
        let report = generate_with_media(
            &model,
            &mut state,
            Some(ROLE_CHAT),
            &media,
            "User: Describe this.\nAssistant: ",
            &params,
            |_| true,
        );
        assert!(report.tokens > 0);
        assert_eq!(report.state_bytes, model.state_bytes_per_agent());
    }
}
