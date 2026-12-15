use crate::architecture::MAX_RUNNABLE_EMBEDDING_DIM;
use image::{imageops, ImageFormat, ImageReader, Limits, RgbImage};
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

pub(crate) const MAX_IMAGE_FILE_BYTES: u64 = 5 * 1024 * 1024;
pub(crate) const IMAGE_PATCH_SIZE: u32 = 48;
pub(crate) const MAX_IMAGE_PATCHES: usize = 16;
const MAX_IMAGE_SIDE: u32 = IMAGE_PATCH_SIZE * 4;
const MAX_DECODE_DIMENSION: u32 = 8192;
const MAX_DECODE_PIXELS: u64 = 8_000_000;
const MAX_DECODE_ALLOC_BYTES: u64 = 64 * 1024 * 1024;
const IMAGE_PATCH_VALUES: usize = (IMAGE_PATCH_SIZE * IMAGE_PATCH_SIZE * 3) as usize;
const IMAGE_PROJECTION_SALT: u64 = 0x494d_475f_5052_4f4a;
const IMAGE_X_POSITION_SALT: u64 = 0x494d_475f_585f_504f;
const IMAGE_Y_POSITION_SALT: u64 = 0x494d_475f_595f_504f;

/// Decode a bounded local image and project its 48×48 RGB patches into the procedural embedding width.
/// The projection is deterministic and seed-derived, not learned or a pretrained vision encoder.
pub(crate) fn load_image_patch_embeddings(
    path: &Path,
    seed: u64,
    embedding_dim: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if !(1..=MAX_RUNNABLE_EMBEDDING_DIM).contains(&embedding_dim) {
        return Err(
            "Image projection embedding width is outside the runnable model bounds.".into(),
        );
    }
    let image = decode_local_image(path)?;
    project_image_patches(&image, seed, embedding_dim)
}

fn decode_local_image(path: &Path) -> Result<RgbImage, String> {
    let file = File::open(path).map_err(|error| format!("Could not open image: {error}"))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("Could not inspect image file: {error}"))?;
    if !metadata.is_file() {
        return Err("Image input must be one local PNG, JPEG, or BMP file.".into());
    }
    if metadata.len() > MAX_IMAGE_FILE_BYTES {
        return Err(format!(
            "Image file exceeds the {} MiB input limit.",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        ));
    }

    let read_limit = MAX_IMAGE_FILE_BYTES + 1;
    let mut encoded = Vec::with_capacity(metadata.len().min(MAX_IMAGE_FILE_BYTES) as usize);
    file.take(read_limit)
        .read_to_end(&mut encoded)
        .map_err(|error| format!("Could not read image file: {error}"))?;
    if encoded.len() as u64 > MAX_IMAGE_FILE_BYTES {
        return Err(format!(
            "Image file exceeds the {} MiB input limit.",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        ));
    }

    decode_image_bytes(&encoded)
}

pub(crate) fn decode_image_bytes(encoded: &[u8]) -> Result<RgbImage, String> {
    let reader = ImageReader::new(Cursor::new(encoded))
        .with_guessed_format()
        .map_err(|error| format!("Could not identify image format: {error}"))?;
    let format = match reader.format() {
        Some(format @ (ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::Bmp)) => format,
        _ => return Err("Unsupported image format. Use PNG, JPEG, or BMP.".into()),
    };
    let (width, height) = reader
        .into_dimensions()
        .map_err(|error| format!("Could not read image dimensions: {error}"))?;
    validate_image_dimensions(width, height)?;

    let mut reader = ImageReader::with_format(Cursor::new(encoded), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIMENSION);
    limits.max_image_height = Some(MAX_DECODE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let decoded = reader
        .decode()
        .map_err(|error| format!("Could not decode image: {error}"))?;
    Ok(decoded.to_rgb8())
}

pub(crate) fn validate_image_dimensions(width: u32, height: u32) -> Result<(), String> {
    let pixels = u64::from(width) * u64::from(height);
    if width == 0
        || height == 0
        || width > MAX_DECODE_DIMENSION
        || height > MAX_DECODE_DIMENSION
        || pixels > MAX_DECODE_PIXELS
    {
        return Err(format!(
            "Image dimensions exceed the bounded decoder limit (maximum {MAX_DECODE_DIMENSION} per side and {MAX_DECODE_PIXELS} pixels)."
        ));
    }
    Ok(())
}

pub(crate) fn project_image_patches(
    image: &RgbImage,
    seed: u64,
    embedding_dim: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if image.width() == 0 || image.height() == 0 {
        return Err("Image has no pixels to project.".into());
    }
    if !(1..=MAX_RUNNABLE_EMBEDDING_DIM).contains(&embedding_dim) {
        return Err(
            "Image projection embedding width is outside the runnable model bounds.".into(),
        );
    }

    let bounded = if image.width() > MAX_IMAGE_SIDE || image.height() > MAX_IMAGE_SIDE {
        imageops::thumbnail(image, MAX_IMAGE_SIDE, MAX_IMAGE_SIDE)
    } else {
        image.clone()
    };
    let columns = bounded.width().div_ceil(IMAGE_PATCH_SIZE);
    let rows = bounded.height().div_ceil(IMAGE_PATCH_SIZE);
    let patch_count = (columns * rows) as usize;
    if patch_count == 0 || patch_count > MAX_IMAGE_PATCHES {
        return Err("Image patch count exceeds the bounded multimodal input limit.".into());
    }

    let projection_scale = (IMAGE_PATCH_VALUES as f32).sqrt().recip();
    let mut patches = Vec::with_capacity(patch_count);
    for row in 0..rows {
        for column in 0..columns {
            let mut embedding = vec![0.0; embedding_dim];
            for patch_y in 0..IMAGE_PATCH_SIZE {
                let image_y = (row * IMAGE_PATCH_SIZE + patch_y).min(bounded.height() - 1);
                for patch_x in 0..IMAGE_PATCH_SIZE {
                    let image_x = (column * IMAGE_PATCH_SIZE + patch_x).min(bounded.width() - 1);
                    let pixel = bounded.get_pixel(image_x, image_y);
                    let pixel_offset = ((patch_y * IMAGE_PATCH_SIZE + patch_x) * 3) as usize;
                    for channel in 0..3 {
                        let input_index = pixel_offset + channel;
                        let value = f32::from(pixel[channel]) / 255.0;
                        for (dimension, projected) in embedding.iter_mut().enumerate() {
                            let weight = seeded_trit(
                                seed ^ IMAGE_PROJECTION_SALT,
                                input_index,
                                dimension,
                                0,
                            ) as f32;
                            *projected += value * weight;
                        }
                    }
                }
            }

            let x_position = if columns > 1 {
                column as f32 / (columns - 1) as f32 * 2.0 - 1.0
            } else {
                0.0
            };
            let y_position = if rows > 1 {
                row as f32 / (rows - 1) as f32 * 2.0 - 1.0
            } else {
                0.0
            };
            for (dimension, projected) in embedding.iter_mut().enumerate() {
                *projected *= projection_scale;
                *projected += x_position
                    * seeded_trit(seed ^ IMAGE_X_POSITION_SALT, dimension, 0, 0) as f32
                    * 0.1;
                *projected += y_position
                    * seeded_trit(seed ^ IMAGE_Y_POSITION_SALT, dimension, 0, 0) as f32
                    * 0.1;
            }
            if embedding_dim > 1 {
                layer_normalize(&mut embedding);
            }
            if embedding.iter().any(|value| !value.is_finite()) {
                return Err("Image projection produced a non-finite value.".into());
            }
            patches.push(embedding);
        }
    }
    Ok(patches)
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
    use image::{DynamicImage, Rgb};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_path(label: &str) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "seedcore-image-{label}-{}-{nonce}",
            std::process::id()
        ))
    }

    fn write_png(path: &Path, image: RgbImage) {
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(image)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        fs::write(path, encoded.into_inner()).unwrap();
    }

    #[test]
    fn decoder_accepts_bounded_png_and_returns_finite_patch_vectors() {
        let path = temporary_path("valid.png");
        write_png(&path, RgbImage::from_pixel(60, 50, Rgb([210, 80, 30])));

        let patches = load_image_patch_embeddings(&path, 0x5eed_c0de, 8).unwrap();
        let _ = fs::remove_file(path);
        assert_eq!(patches.len(), 4);
        assert!(patches.iter().all(|patch| patch.len() == 8));
        assert!(patches.iter().flatten().all(|value| value.is_finite()));
    }

    #[test]
    fn decoder_rejects_oversized_encoded_files_and_malformed_data() {
        let oversized = temporary_path("oversized.bin");
        fs::write(&oversized, vec![0_u8; MAX_IMAGE_FILE_BYTES as usize + 1]).unwrap();
        assert!(decode_local_image(&oversized)
            .unwrap_err()
            .contains("exceeds the 5 MiB input limit"));
        let _ = fs::remove_file(oversized);

        let malformed = temporary_path("malformed.png");
        fs::write(&malformed, b"not an image").unwrap();
        assert!(decode_local_image(&malformed).is_err());
        let _ = fs::remove_file(malformed);
    }

    #[test]
    fn dimension_limits_reject_zero_extreme_and_excess_pixel_inputs() {
        assert!(validate_image_dimensions(0, 48).is_err());
        assert!(validate_image_dimensions(MAX_DECODE_DIMENSION + 1, 1).is_err());
        assert!(validate_image_dimensions(MAX_DECODE_PIXELS as u32, 2).is_err());
        assert!(validate_image_dimensions(48, 48).is_ok());
    }

    #[test]
    fn image_projection_is_seeded_spatial_and_capped_at_sixteen_patches() {
        let red = RgbImage::from_pixel(48, 48, Rgb([255, 0, 0]));
        let blue = RgbImage::from_pixel(48, 48, Rgb([0, 0, 255]));
        let red_projection = project_image_patches(&red, 0x5eed, 8).unwrap();
        let blue_projection = project_image_patches(&blue, 0x5eed, 8).unwrap();
        assert_eq!(red_projection.len(), 1);
        assert_ne!(red_projection, blue_projection);
        assert_eq!(
            red_projection,
            project_image_patches(&red, 0x5eed, 8).unwrap()
        );

        let large = RgbImage::from_pixel(800, 800, Rgb([20, 40, 60]));
        assert_eq!(
            project_image_patches(&large, 0x5eed, 8).unwrap().len(),
            MAX_IMAGE_PATCHES
        );
    }
}
