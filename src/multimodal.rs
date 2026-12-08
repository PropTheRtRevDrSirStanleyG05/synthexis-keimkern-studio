use crate::architecture::MAX_RUNNABLE_EMBEDDING_DIM;
use crate::image_input::{
    load_image_patch_embeddings, project_image_patches, validate_image_dimensions,
    MAX_IMAGE_PATCHES,
};
use crate::media_input::{decode_local_audio_pcm, decode_local_video};
use image::RgbImage;
use std::path::{Path, PathBuf};

pub const AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
pub const AUDIO_CHUNK_SAMPLES: usize = 640;
pub const MAX_AUDIO_SECONDS: usize = 30;
pub const MAX_AUDIO_SAMPLES: usize = AUDIO_SAMPLE_RATE_HZ as usize * MAX_AUDIO_SECONDS;
pub const MAX_AUDIO_CHUNKS: usize = MAX_AUDIO_SAMPLES.div_ceil(AUDIO_CHUNK_SAMPLES);
pub const MAX_SAMPLED_VIDEO_FRAMES: usize = 8;
pub const MAX_VIDEO_SECONDS: f32 = 30.0;
pub const MAX_MULTIMODAL_TOKENS: usize = 1024;
pub const MAX_MULTIMODAL_PARTS: usize = 8;
const AUDIO_PROJECTION_SALT: u64 = 0x4155_4449_4f5f_5052;
const AUDIO_EMBEDDING_DIM: usize = AUDIO_CHUNK_SAMPLES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputModality {
    ImagePatch,
    AudioChunk,
    VideoFramePatch,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedToken {
    pub modality: InputModality,
    /// Timestamp is metadata used to interleave video frames and audio chunks. It is not
    /// added to the vector; recurrence consumes tokens in this order.
    pub timestamp_seconds: f32,
    /// Index of the independently selected file in the example's ordered media bundle.
    pub media_part_index: usize,
    /// Position in the final shared stream (or within a standalone projected file).
    pub sequence_index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedMultimodalInput {
    pub embedding_dim: usize,
    pub tokens: Vec<ProjectedToken>,
}

impl ProjectedMultimodalInput {
    pub fn embeddings(&self) -> Vec<Vec<f32>> {
        self.tokens
            .iter()
            .map(|token| token.embedding.clone())
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// A frame already sampled and decoded by the bounded local-media adapter. The projection module
/// remains independent of the codec and accepts only caller-owned RGB frames.
#[derive(Debug)]
pub struct SampledVideoFrame<'a> {
    pub timestamp_seconds: f32,
    pub rgb: &'a RgbImage,
}

/// Decode a bounded local still image using the existing PNG/JPEG/BMP path and tag its patch
/// vectors as image tokens in the shared procedural embedding width.
pub fn project_local_image(
    path: &Path,
    seed: u64,
    embedding_dim: usize,
) -> Result<ProjectedMultimodalInput, String> {
    validate_embedding_dim(embedding_dim)?;
    let embeddings = load_image_patch_embeddings(path, seed, embedding_dim)?;
    let tokens = embeddings
        .into_iter()
        .enumerate()
        .map(|(sequence_index, embedding)| ProjectedToken {
            modality: InputModality::ImagePatch,
            timestamp_seconds: 0.0,
            media_part_index: 0,
            sequence_index,
            embedding,
        })
        .collect::<Vec<_>>();
    checked_input(embedding_dim, tokens)
}

/// Project normalized mono float PCM at 16 kHz in zero-padded 40 ms / 640-sample chunks.
/// The generated ternary projection is fixed by `seed`; it is not learned or a speech encoder.
pub fn project_audio_pcm(
    samples: &[f32],
    sample_rate_hz: u32,
    seed: u64,
    embedding_dim: usize,
) -> Result<ProjectedMultimodalInput, String> {
    validate_embedding_dim(embedding_dim)?;
    if sample_rate_hz != AUDIO_SAMPLE_RATE_HZ {
        return Err(format!(
            "Audio projection expects mono PCM at {AUDIO_SAMPLE_RATE_HZ} Hz; resampling is not included."
        ));
    }
    if samples.is_empty() {
        return Err("Audio input must contain at least one sample.".into());
    }
    if samples.len() > MAX_AUDIO_SAMPLES {
        return Err(format!(
            "Audio input exceeds the {MAX_AUDIO_SECONDS}-second bounded projection limit."
        ));
    }
    if samples
        .iter()
        .any(|sample| !sample.is_finite() || !(-1.0..=1.0).contains(sample))
    {
        return Err("Audio samples must be finite normalized mono PCM values in [-1, 1].".into());
    }

    let tokens = samples
        .chunks(AUDIO_CHUNK_SAMPLES)
        .enumerate()
        .map(|(chunk_index, chunk)| ProjectedToken {
            modality: InputModality::AudioChunk,
            timestamp_seconds: chunk_index as f32 * 0.04,
            media_part_index: 0,
            sequence_index: chunk_index,
            embedding: project_audio_chunk(chunk, seed, embedding_dim),
        })
        .collect::<Vec<_>>();
    checked_input(embedding_dim, tokens)
}

/// Fuse caller-sampled RGB frames and optional 16 kHz mono audio into one temporally ordered
/// stream of vectors. Each image patch carries 2D patch position in its vector; audio uses
/// sequence order and receives no separate positional embedding.
pub fn project_sampled_video(
    frames: &[SampledVideoFrame<'_>],
    audio_samples: Option<&[f32]>,
    audio_sample_rate_hz: u32,
    seed: u64,
    embedding_dim: usize,
) -> Result<ProjectedMultimodalInput, String> {
    validate_embedding_dim(embedding_dim)?;
    if frames.is_empty() || frames.len() > MAX_SAMPLED_VIDEO_FRAMES {
        return Err(format!(
            "Video projection expects 1–{MAX_SAMPLED_VIDEO_FRAMES} sampled frames."
        ));
    }
    let mut previous_timestamp = None;
    let mut tokens = Vec::new();
    for (frame_index, frame) in frames.iter().enumerate() {
        if !frame.timestamp_seconds.is_finite()
            || !(0.0..=MAX_VIDEO_SECONDS).contains(&frame.timestamp_seconds)
            || previous_timestamp.is_some_and(|previous| frame.timestamp_seconds <= previous)
        {
            return Err(format!(
                "Video frames must have strictly increasing timestamps from 0 to {MAX_VIDEO_SECONDS} seconds."
            ));
        }
        validate_image_dimensions(frame.rgb.width(), frame.rgb.height())?;
        previous_timestamp = Some(frame.timestamp_seconds);
        let embeddings = project_image_patches(frame.rgb, seed, embedding_dim)?;
        if embeddings.len() > MAX_IMAGE_PATCHES {
            return Err("Video frame produced more than the bounded image patch count.".into());
        }
        tokens.extend(
            embeddings
                .into_iter()
                .enumerate()
                .map(|(patch_index, embedding)| ProjectedToken {
                    modality: InputModality::VideoFramePatch,
                    timestamp_seconds: frame.timestamp_seconds,
                    media_part_index: 0,
                    sequence_index: frame_index * MAX_IMAGE_PATCHES + patch_index,
                    embedding,
                }),
        );
    }

    if let Some(samples) = audio_samples {
        let audio = project_audio_pcm(samples, audio_sample_rate_hz, seed, embedding_dim)?;
        tokens.extend(audio.tokens);
    }
    tokens.sort_by(|left, right| {
        left.timestamp_seconds
            .total_cmp(&right.timestamp_seconds)
            .then_with(|| modality_order(left.modality).cmp(&modality_order(right.modality)))
            .then_with(|| left.sequence_index.cmp(&right.sequence_index))
    });
    checked_input(embedding_dim, tokens)
}

/// Decode and project one bounded local media file through the same fixed, seed-derived
/// projectors used by Assistant conditioning. No projector weights are learned or loaded.
pub(crate) fn project_local_media_file(
    path: &Path,
    seed: u64,
    embedding_dim: usize,
) -> Result<ProjectedMultimodalInput, String> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "png" | "jpg" | "jpeg" | "bmp" => project_local_image(path, seed, embedding_dim),
        "wav" | "mp3" | "flac" | "ogg" | "opus" | "m4a" | "aac" | "aif" | "aiff"
        | "wma" => {
            let samples = decode_local_audio_pcm(path)?;
            project_audio_pcm(&samples, AUDIO_SAMPLE_RATE_HZ, seed, embedding_dim)
        }
        "mp4" | "m4v" | "mov" | "mkv" | "webm" | "avi" | "mpeg" | "mpg" | "wmv" => {
            let decoded = decode_local_video(path)?;
            let frames = decoded
                .frames
                .iter()
                .map(|frame| SampledVideoFrame {
                    timestamp_seconds: frame.timestamp_seconds,
                    rgb: &frame.rgb,
                })
                .collect::<Vec<_>>();
            project_sampled_video(
                &frames,
                decoded.audio_samples.as_deref(),
                AUDIO_SAMPLE_RATE_HZ,
                seed,
                embedding_dim,
            )
        }
        _ => Err("Unsupported paired media type. Use PNG/JPEG/BMP, a supported local audio file, or a supported local video file.".into()),
    }
}

/// Project an ordered set of independent local files into one bounded shared stream. Each file is
/// decoded through the same strict image/audio/video adapter; source-list order is retained, while
/// timestamps remain local to each part and video-internal audiovisual tokens stay sorted.
pub(crate) fn project_local_media_parts(
    paths: &[PathBuf],
    seed: u64,
    embedding_dim: usize,
) -> Result<ProjectedMultimodalInput, String> {
    if paths.is_empty() || paths.len() > MAX_MULTIMODAL_PARTS {
        return Err(format!(
            "A multimodal example must contain 1–{MAX_MULTIMODAL_PARTS} ordered media parts."
        ));
    }
    let mut tokens = Vec::new();
    for (part_index, path) in paths.iter().enumerate() {
        let part = project_local_media_file(path, seed, embedding_dim).map_err(|error| {
            format!(
                "Media part {} could not be decoded/projected: {error}",
                part_index + 1
            )
        })?;
        if tokens.len().saturating_add(part.tokens.len()) > MAX_MULTIMODAL_TOKENS {
            return Err(format!(
                "Combined media parts exceed the {MAX_MULTIMODAL_TOKENS}-token safety limit."
            ));
        }
        for mut token in part.tokens {
            token.media_part_index = part_index;
            token.sequence_index = tokens.len();
            tokens.push(token);
        }
    }
    checked_input(embedding_dim, tokens)
}

fn project_audio_chunk(chunk: &[f32], seed: u64, embedding_dim: usize) -> Vec<f32> {
    let scale = (AUDIO_EMBEDDING_DIM as f32).sqrt().recip();
    let mut embedding = vec![0.0_f32; embedding_dim];
    for (sample_index, sample) in chunk.iter().copied().enumerate() {
        for (dimension, projected) in embedding.iter_mut().enumerate() {
            *projected += sample
                * seeded_trit(seed ^ AUDIO_PROJECTION_SALT, sample_index, dimension, 0) as f32
                * scale;
        }
    }
    if embedding_dim > 1 {
        layer_normalize(&mut embedding);
    }
    embedding
}

fn checked_input(
    embedding_dim: usize,
    tokens: Vec<ProjectedToken>,
) -> Result<ProjectedMultimodalInput, String> {
    if tokens.is_empty() || tokens.len() > MAX_MULTIMODAL_TOKENS {
        return Err(format!(
            "Projected media token count must be between 1 and {MAX_MULTIMODAL_TOKENS}."
        ));
    }
    if tokens.iter().any(|token| {
        token.embedding.len() != embedding_dim
            || token.embedding.iter().any(|value| !value.is_finite())
            || !token.timestamp_seconds.is_finite()
    }) {
        return Err("Projected multimodal tokens failed shape or finite-value validation.".into());
    }
    Ok(ProjectedMultimodalInput {
        embedding_dim,
        tokens,
    })
}

fn validate_embedding_dim(embedding_dim: usize) -> Result<(), String> {
    if !(1..=MAX_RUNNABLE_EMBEDDING_DIM).contains(&embedding_dim) {
        return Err("Multimodal projection width is outside the runnable model bounds.".into());
    }
    Ok(())
}

fn modality_order(modality: InputModality) -> u8 {
    match modality {
        InputModality::VideoFramePatch => 0,
        InputModality::ImagePatch => 1,
        InputModality::AudioChunk => 2,
    }
}

fn layer_normalize(values: &mut [f32]) {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / values.len() as f32;
    let scale = (variance + 1e-5).sqrt().recip();
    for value in values {
        *value = (*value - mean) * scale;
    }
}

fn seeded_trit(seed: u64, input: usize, output: usize, branch: usize) -> i8 {
    let key = seed
        ^ (input as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (output as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (branch as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    (mix64(key) % 3) as i8 - 1
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_uses_640_sample_chunks_and_shared_embedding_width() {
        let samples = (0..AUDIO_CHUNK_SAMPLES * 2)
            .map(|index| ((index as f32 * 0.03).sin()) * 0.5)
            .collect::<Vec<_>>();
        let first = project_audio_pcm(&samples, AUDIO_SAMPLE_RATE_HZ, 42, 8).unwrap();
        let repeated = project_audio_pcm(&samples, AUDIO_SAMPLE_RATE_HZ, 42, 8).unwrap();
        assert_eq!(first, repeated);
        assert_eq!(first.tokens.len(), 2);
        assert!(first
            .tokens
            .iter()
            .all(|token| token.modality == InputModality::AudioChunk));
        assert_eq!(first.tokens[0].timestamp_seconds, 0.0);
        assert_eq!(first.tokens[1].timestamp_seconds, 0.04);
        assert!(first.tokens.iter().all(|token| token.embedding.len() == 8));
        assert!(first
            .tokens
            .iter()
            .flat_map(|token| &token.embedding)
            .all(|value| value.is_finite()));
    }

    #[test]
    fn audio_rejects_unresampled_invalid_and_unbounded_pcm() {
        assert!(project_audio_pcm(&[0.0; 640], 48_000, 42, 8).is_err());
        assert!(project_audio_pcm(&[f32::NAN], AUDIO_SAMPLE_RATE_HZ, 42, 8).is_err());
        assert!(project_audio_pcm(&[1.2], AUDIO_SAMPLE_RATE_HZ, 42, 8).is_err());
        assert!(project_audio_pcm(
            &vec![0.0; MAX_AUDIO_SAMPLES + 1],
            AUDIO_SAMPLE_RATE_HZ,
            42,
            8,
        )
        .is_err());
    }

    #[test]
    fn video_fuses_sampled_frames_and_audio_in_timestamp_order() {
        let first = RgbImage::from_pixel(48, 48, image::Rgb([220, 20, 10]));
        let later = RgbImage::from_pixel(48, 48, image::Rgb([10, 20, 220]));
        let frames = [
            SampledVideoFrame {
                timestamp_seconds: 0.0,
                rgb: &first,
            },
            SampledVideoFrame {
                timestamp_seconds: 0.08,
                rgb: &later,
            },
        ];
        let audio = vec![0.25_f32; AUDIO_CHUNK_SAMPLES * 3];
        let fused =
            project_sampled_video(&frames, Some(&audio), AUDIO_SAMPLE_RATE_HZ, 0x5eed, 8).unwrap();
        assert_eq!(fused.embedding_dim, 8);
        assert_eq!(fused.tokens.len(), 5);
        assert_eq!(
            fused
                .tokens
                .iter()
                .map(|token| token.modality)
                .collect::<Vec<_>>(),
            vec![
                InputModality::VideoFramePatch,
                InputModality::AudioChunk,
                InputModality::AudioChunk,
                InputModality::VideoFramePatch,
                InputModality::AudioChunk,
            ]
        );
        assert!(fused
            .tokens
            .windows(2)
            .all(|pair| pair[0].timestamp_seconds <= pair[1].timestamp_seconds));
    }

    #[test]
    fn video_rejects_unsorted_excess_or_invalid_sampled_frames() {
        let frame = RgbImage::from_pixel(48, 48, image::Rgb([1, 2, 3]));
        let unordered = [
            SampledVideoFrame {
                timestamp_seconds: 1.0,
                rgb: &frame,
            },
            SampledVideoFrame {
                timestamp_seconds: 0.0,
                rgb: &frame,
            },
        ];
        assert!(project_sampled_video(&unordered, None, AUDIO_SAMPLE_RATE_HZ, 1, 8).is_err());
        let excessive = (0..=MAX_SAMPLED_VIDEO_FRAMES)
            .map(|index| SampledVideoFrame {
                timestamp_seconds: index as f32,
                rgb: &frame,
            })
            .collect::<Vec<_>>();
        assert!(project_sampled_video(&excessive, None, AUDIO_SAMPLE_RATE_HZ, 1, 8).is_err());
    }
}
