use image::RgbImage;
use serde_json::Value;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

pub const MAX_MEDIA_FILE_BYTES: u64 = 50 * 1024 * 1024;
pub const MAX_MEDIA_DURATION_SECONDS: f64 = 30.0;
pub const MAX_DECODED_VIDEO_FRAMES: usize = 8;
pub const DECODED_VIDEO_FRAME_SIDE: u32 = 192;
const MAX_SOURCE_VIDEO_SIDE: u32 = 8192;
const MAX_SOURCE_VIDEO_PIXELS: u64 = 8_000_000;
const MAX_SOURCE_VIDEO_FPS: f64 = 60.0;
const MAX_SOURCE_VIDEO_FRAMES: f64 = 1800.0;
const MAX_PROBE_OUTPUT_BYTES: usize = 64 * 1024;
const MAX_STDERR_BYTES: usize = 16 * 1024;
const PROBE_TIMEOUT: Duration = Duration::from_secs(15);
const DECODE_TIMEOUT: Duration = Duration::from_secs(60);
const VIDEO_FRAME_BYTES: usize =
    DECODED_VIDEO_FRAME_SIDE as usize * DECODED_VIDEO_FRAME_SIDE as usize * 3;

#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub timestamp_seconds: f32,
    pub rgb: RgbImage,
}

#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub frames: Vec<DecodedVideoFrame>,
    pub audio_samples: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy)]
struct VideoStreamInfo {
    width: u32,
    height: u32,
    frame_rate: f64,
}

#[derive(Debug, Clone, Copy)]
struct MediaInfo {
    duration_seconds: f64,
    has_audio: bool,
    video: Option<VideoStreamInfo>,
}

/// Decode a local audio file to normalized mono f32 PCM at 16 kHz. FFmpeg is a media decoder only;
/// no model, weights, network access, or temporary files are involved.
pub fn decode_local_audio_pcm(path: &Path) -> Result<Vec<f32>, String> {
    let canonical = validate_local_file(path, MediaKind::Audio)?;
    let info = probe_media(&canonical)?;
    ensure_bounded_duration(info.duration_seconds)?;
    if !info.has_audio {
        return Err("The selected local file does not contain an audio stream.".into());
    }
    decode_audio_track(&canonical)
}

/// Decode up to eight evenly sampled, 192×192 RGB frames and the video's optional first audio
/// stream. The returned vectors own their memory and are released deterministically on drop.
pub fn decode_local_video(path: &Path) -> Result<DecodedVideo, String> {
    let canonical = validate_local_file(path, MediaKind::Video)?;
    let info = probe_media(&canonical)?;
    ensure_bounded_duration(info.duration_seconds)?;
    let video = info
        .video
        .ok_or_else(|| "The selected local file does not contain a video stream.".to_string())?;
    validate_video_stream(info.duration_seconds, video)?;

    let sampling_rate =
        (MAX_DECODED_VIDEO_FRAMES as f64 / info.duration_seconds).min(MAX_SOURCE_VIDEO_FPS);
    let filter = format!(
        "fps={sampling_rate:.8},scale={DECODED_VIDEO_FRAME_SIDE}:{DECODED_VIDEO_FRAME_SIDE}:force_original_aspect_ratio=decrease,pad={DECODED_VIDEO_FRAME_SIDE}:{DECODED_VIDEO_FRAME_SIDE}:(ow-iw)/2:(oh-ih)/2:color=black,format=rgb24"
    );
    let frame_limit = VIDEO_FRAME_BYTES * MAX_DECODED_VIDEO_FRAMES;
    let output = run_bounded_command(
        ffmpeg_command(&canonical).args([
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            &filter,
            "-frames:v",
            "8",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]),
        frame_limit,
        DECODE_TIMEOUT,
        "FFmpeg video decoder",
    )?;
    if output.is_empty() || !output.len().is_multiple_of(VIDEO_FRAME_BYTES) {
        return Err("FFmpeg returned an incomplete or empty sampled video frame stream.".into());
    }
    let frame_count = output.len() / VIDEO_FRAME_BYTES;
    if frame_count > MAX_DECODED_VIDEO_FRAMES {
        return Err("Decoded video exceeded the eight-frame sampling limit.".into());
    }

    let frame_interval = 1.0 / sampling_rate;
    let frames = output
        .chunks_exact(VIDEO_FRAME_BYTES)
        .enumerate()
        .map(|(index, bytes)| {
            let rgb = RgbImage::from_raw(
                DECODED_VIDEO_FRAME_SIDE,
                DECODED_VIDEO_FRAME_SIDE,
                bytes.to_vec(),
            )
            .ok_or_else(|| "Could not assemble a decoded RGB video frame.".to_string())?;
            Ok(DecodedVideoFrame {
                timestamp_seconds: (index as f64 * frame_interval) as f32,
                rgb,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let audio_samples = if info.has_audio {
        Some(decode_audio_track(&canonical)?)
    } else {
        None
    };
    Ok(DecodedVideo {
        frames,
        audio_samples,
    })
}

#[derive(Debug, Clone, Copy)]
enum MediaKind {
    Audio,
    Video,
}

fn validate_local_file(path: &Path, kind: MediaKind) -> Result<PathBuf, String> {
    let metadata =
        fs::metadata(path).map_err(|error| format!("Could not inspect media file: {error}"))?;
    if !metadata.is_file() {
        return Err("Media input must be one local regular file.".into());
    }
    if metadata.len() > MAX_MEDIA_FILE_BYTES {
        return Err(format!(
            "Media file exceeds the {} MiB input limit.",
            MAX_MEDIA_FILE_BYTES / (1024 * 1024)
        ));
    }

    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let supported = match kind {
        MediaKind::Audio => matches!(
            extension.as_str(),
            "wav" | "mp3" | "flac" | "ogg" | "opus" | "m4a" | "aac" | "aif" | "aiff" | "wma"
        ),
        MediaKind::Video => matches!(
            extension.as_str(),
            "mp4" | "m4v" | "mov" | "mkv" | "webm" | "avi" | "mpeg" | "mpg" | "wmv"
        ),
    };
    if !supported {
        return Err(match kind {
            MediaKind::Audio => "Unsupported audio extension. Use WAV, MP3, FLAC, Ogg/Opus, M4A, AAC, AIFF, or WMA (subject to the installed FFmpeg build).".into(),
            MediaKind::Video => "Unsupported video extension. Use MP4, MOV, MKV, WebM, AVI, MPEG, or WMV (subject to the installed FFmpeg build).".into(),
        });
    }
    path.canonicalize()
        .map_err(|error| format!("Could not resolve local media path: {error}"))
}

fn probe_media(path: &Path) -> Result<MediaInfo, String> {
    let output = run_bounded_command(
        Command::new("ffprobe").args([
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate,duration",
            "-of",
            "json",
            "-i",
        ]).arg(path),
        MAX_PROBE_OUTPUT_BYTES,
        PROBE_TIMEOUT,
        "FFprobe media inspector",
    )?;
    let root: Value = serde_json::from_slice(&output)
        .map_err(|error| format!("FFprobe returned invalid stream metadata: {error}"))?;
    let streams = root
        .get("streams")
        .and_then(Value::as_array)
        .ok_or_else(|| "FFprobe could not identify media streams in this file.".to_string())?;
    let format_duration = root
        .get("format")
        .and_then(|format| format.get("duration"))
        .and_then(parse_json_number);
    let stream_duration = streams
        .iter()
        .filter_map(|stream| stream.get("duration").and_then(parse_json_number))
        .fold(None, |current: Option<f64>, duration| {
            Some(current.map_or(duration, |value| value.max(duration)))
        });
    let duration_seconds = longest_known_duration(format_duration, stream_duration)
        .ok_or_else(|| "Could not determine the local media duration.".to_string())?;
    ensure_bounded_duration(duration_seconds)?;

    let has_audio = streams.iter().any(|stream| {
        stream
            .get("codec_type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind == "audio")
    });
    let video = streams.iter().find_map(|stream| {
        if stream
            .get("codec_type")
            .and_then(Value::as_str)
            .is_none_or(|kind| kind != "video")
        {
            return None;
        }
        let width = stream
            .get("width")?
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())?;
        let height = stream
            .get("height")?
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())?;
        let frame_rate = stream
            .get("avg_frame_rate")
            .and_then(parse_frame_rate)
            .or_else(|| stream.get("r_frame_rate").and_then(parse_frame_rate))?;
        Some(VideoStreamInfo {
            width,
            height,
            frame_rate,
        })
    });

    Ok(MediaInfo {
        duration_seconds,
        has_audio,
        video,
    })
}

fn parse_json_number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse::<f64>().ok())
        .filter(|number| number.is_finite() && *number > 0.0)
}

fn parse_frame_rate(value: &Value) -> Option<f64> {
    let text = value.as_str()?;
    if let Some((numerator, denominator)) = text.split_once('/') {
        let numerator = numerator.parse::<f64>().ok()?;
        let denominator = denominator.parse::<f64>().ok()?;
        (denominator > 0.0).then_some(numerator / denominator)
    } else {
        text.parse::<f64>().ok()
    }
    .filter(|rate| rate.is_finite() && *rate > 0.0)
}

fn longest_known_duration(
    format_duration: Option<f64>,
    stream_duration: Option<f64>,
) -> Option<f64> {
    format_duration
        .into_iter()
        .chain(stream_duration)
        .reduce(f64::max)
}

fn ensure_bounded_duration(duration_seconds: f64) -> Result<(), String> {
    if !duration_seconds.is_finite()
        || duration_seconds <= 0.0
        || duration_seconds > MAX_MEDIA_DURATION_SECONDS
    {
        return Err(format!(
            "Media duration must be greater than 0 and no longer than {MAX_MEDIA_DURATION_SECONDS:.0} seconds."
        ));
    }
    Ok(())
}

fn validate_video_stream(duration_seconds: f64, video: VideoStreamInfo) -> Result<(), String> {
    let pixels = u64::from(video.width) * u64::from(video.height);
    if video.width == 0
        || video.height == 0
        || video.width > MAX_SOURCE_VIDEO_SIDE
        || video.height > MAX_SOURCE_VIDEO_SIDE
        || pixels > MAX_SOURCE_VIDEO_PIXELS
    {
        return Err(format!(
            "Video source dimensions exceed the bounded decoder limit ({MAX_SOURCE_VIDEO_SIDE} per side, {MAX_SOURCE_VIDEO_PIXELS} pixels total)."
        ));
    }
    if !video.frame_rate.is_finite()
        || video.frame_rate <= 0.0
        || video.frame_rate > MAX_SOURCE_VIDEO_FPS
    {
        return Err(format!(
            "Video source frame rate must be known and no higher than {MAX_SOURCE_VIDEO_FPS:.0} fps."
        ));
    }
    if duration_seconds * video.frame_rate > MAX_SOURCE_VIDEO_FRAMES {
        return Err(format!(
            "Video source exceeds the bounded {:.0}-frame decode budget.",
            MAX_SOURCE_VIDEO_FRAMES
        ));
    }
    Ok(())
}

fn decode_audio_track(path: &Path) -> Result<Vec<f32>, String> {
    let audio_limit_bytes = crate::multimodal::MAX_AUDIO_SAMPLES * std::mem::size_of::<f32>();
    let output = run_bounded_command(
        ffmpeg_command(path).args([
            "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", "30", "-ac", "1", "-ar", "16000", "-f",
            "f32le", "pipe:1",
        ]),
        audio_limit_bytes,
        DECODE_TIMEOUT,
        "FFmpeg audio decoder",
    )?;
    if output.is_empty() || !output.len().is_multiple_of(std::mem::size_of::<f32>()) {
        return Err("FFmpeg returned an incomplete or empty 16 kHz audio stream.".into());
    }
    let samples = output
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect::<Vec<_>>();
    if samples.len() > crate::multimodal::MAX_AUDIO_SAMPLES {
        return Err(format!(
            "Decoded audio exceeds the {}-second sample limit.",
            crate::multimodal::MAX_AUDIO_SECONDS
        ));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err("FFmpeg decoded a non-finite audio sample.".into());
    }
    Ok(samples
        .into_iter()
        .map(|sample| sample.clamp(-1.0, 1.0))
        .collect())
}

fn ffmpeg_command(path: &Path) -> Command {
    let mut command = Command::new("ffmpeg");
    command
        .args([
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
        ])
        .arg(path)
        .stdin(Stdio::null());
    command
}

struct ChildGuard {
    child: Child,
    finished: bool,
}

impl ChildGuard {
    fn terminate(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
            self.finished = true;
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

fn run_bounded_command(
    command: &mut Command,
    max_stdout_bytes: usize,
    timeout: Duration,
    label: &str,
) -> Result<Vec<u8>, String> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = command.spawn().map_err(|error| {
        format!(
            "{label} could not start. Install FFmpeg and FFprobe and ensure both are on PATH ({error})."
        )
    })?;
    let mut guard = ChildGuard {
        child,
        finished: false,
    };
    let stdout = guard
        .child
        .stdout
        .take()
        .ok_or_else(|| format!("{label} did not provide a bounded output stream."))?;
    let stderr = guard
        .child
        .stderr
        .take()
        .ok_or_else(|| format!("{label} did not provide an error stream."))?;

    let overflow = Arc::new(AtomicBool::new(false));
    let stdout_overflow = Arc::clone(&overflow);
    let stdout_reader = thread::Builder::new()
        .name("local-media-stdout".into())
        .spawn(move || {
            let mut bytes = Vec::with_capacity(max_stdout_bytes.min(256 * 1024));
            let mut limited = stdout.take(max_stdout_bytes as u64 + 1);
            limited.read_to_end(&mut bytes)?;
            if bytes.len() > max_stdout_bytes {
                stdout_overflow.store(true, Ordering::Relaxed);
            }
            Ok::<_, io::Error>(bytes)
        })
        .map_err(|error| format!("Could not start bounded {label} output reader: {error}"))?;
    let stderr_reader = match thread::Builder::new()
        .name("local-media-stderr".into())
        .spawn(move || read_bounded_stderr(stderr))
    {
        Ok(reader) => reader,
        Err(error) => {
            guard.terminate();
            let _ = stdout_reader.join();
            return Err(format!("Could not start {label} error reader: {error}"));
        }
    };

    let started = Instant::now();
    let mut status: Option<ExitStatus> = None;
    let mut stop_error = None;
    loop {
        if overflow.load(Ordering::Relaxed) {
            guard.terminate();
            stop_error = Some(format!("{label} output exceeded its bounded size."));
            break;
        }
        match guard.child.try_wait() {
            Ok(Some(exit_status)) => {
                guard.finished = true;
                status = Some(exit_status);
                break;
            }
            Ok(None) if started.elapsed() < timeout => thread::sleep(Duration::from_millis(10)),
            Ok(None) => {
                guard.terminate();
                stop_error = Some(format!("{label} exceeded its bounded decode time."));
                break;
            }
            Err(error) => {
                guard.terminate();
                stop_error = Some(format!("Could not monitor {label}: {error}"));
                break;
            }
        }
    }

    let stdout_result = stdout_reader
        .join()
        .map_err(|_| format!("{label} output reader stopped unexpectedly."))?;
    let stderr_bytes = stderr_reader
        .join()
        .map_err(|_| format!("{label} error reader stopped unexpectedly."))?
        .map_err(|error| format!("Could not read {label} diagnostics: {error}"))?;
    if let Some(error) = stop_error {
        return Err(error);
    }
    if overflow.load(Ordering::Relaxed) {
        return Err(format!("{label} output exceeded its bounded size."));
    }
    let stdout_bytes =
        stdout_result.map_err(|error| format!("Could not read {label} output: {error}"))?;
    let status = status.ok_or_else(|| format!("{label} exited without a status."))?;
    if !status.success() {
        let diagnostics = String::from_utf8_lossy(&stderr_bytes);
        let diagnostics = diagnostics.trim();
        return Err(if diagnostics.is_empty() {
            format!("{label} failed with exit status {status}.")
        } else {
            format!("{label} failed: {diagnostics}")
        });
    }
    Ok(stdout_bytes)
}

fn read_bounded_stderr(mut reader: impl Read) -> io::Result<Vec<u8>> {
    let mut captured = Vec::with_capacity(MAX_STDERR_BYTES);
    let mut buffer = [0_u8; 4096];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        let remaining = MAX_STDERR_BYTES.saturating_sub(captured.len());
        captured.extend_from_slice(&buffer[..count.min(remaining)]);
    }
    Ok(captured)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multimodal::{
        project_audio_pcm, project_sampled_video, SampledVideoFrame, AUDIO_CHUNK_SAMPLES,
        AUDIO_SAMPLE_RATE_HZ, MAX_AUDIO_SAMPLES,
    };
    use std::fs::File;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_path(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let label_path = Path::new(label);
        let stem = label_path
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or(label);
        let suffix = label_path
            .extension()
            .and_then(|value| value.to_str())
            .map(|extension| format!(".{extension}"))
            .unwrap_or_default();
        std::env::temp_dir().join(format!(
            "seedcore-media-{stem}-{}-{nonce}{suffix}",
            std::process::id()
        ))
    }

    fn write_pcm_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut file = File::create(path).unwrap();
        file.write_all(b"RIFF").unwrap();
        file.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
        file.write_all(b"WAVEfmt ").unwrap();
        file.write_all(&16_u32.to_le_bytes()).unwrap();
        file.write_all(&1_u16.to_le_bytes()).unwrap();
        file.write_all(&1_u16.to_le_bytes()).unwrap();
        file.write_all(&sample_rate.to_le_bytes()).unwrap();
        file.write_all(&(sample_rate * 2).to_le_bytes()).unwrap();
        file.write_all(&2_u16.to_le_bytes()).unwrap();
        file.write_all(&16_u16.to_le_bytes()).unwrap();
        file.write_all(b"data").unwrap();
        file.write_all(&data_bytes.to_le_bytes()).unwrap();
        for sample in samples {
            file.write_all(&sample.to_le_bytes()).unwrap();
        }
    }

    fn make_video_fixture(path: &Path) {
        let status = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=5:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=16000:duration=1",
                "-shortest",
                "-c:v",
                "mpeg4",
                "-q:v",
                "5",
                "-c:a",
                "pcm_s16le",
                "-y",
            ])
            .arg(path)
            .status()
            .expect("FFmpeg is required for the local video fixture test");
        assert!(status.success());
    }

    #[test]
    fn wav_fixture_is_decoded_resampled_chunked_and_projected_deterministically() {
        let path = temporary_path("audio.wav");
        let samples = (0..1600)
            .map(|index| ((index as f32 * 0.04).sin() * 20_000.0) as i16)
            .collect::<Vec<_>>();
        write_pcm_wav(&path, 8_000, &samples);

        let decoded = decode_local_audio_pcm(&path).unwrap();
        let repeated = decode_local_audio_pcm(&path).unwrap();
        let projection = project_audio_pcm(&decoded, AUDIO_SAMPLE_RATE_HZ, 0x5eed, 8).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(decoded, repeated);
        assert!((3_190..=3_210).contains(&decoded.len()));
        assert_eq!(
            projection.tokens.len(),
            decoded.len().div_ceil(AUDIO_CHUNK_SAMPLES)
        );
        assert!(projection
            .tokens
            .iter()
            .all(|token| token.embedding.len() == 8));
        assert!(decoded
            .iter()
            .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample)));
    }

    #[test]
    fn video_fixture_is_sampled_with_optional_audio_and_reaches_shared_projection() {
        let path = temporary_path("sample.avi");
        make_video_fixture(&path);
        let decoded = decode_local_video(&path).unwrap();
        let sampled = decoded
            .frames
            .iter()
            .map(|frame| SampledVideoFrame {
                timestamp_seconds: frame.timestamp_seconds,
                rgb: &frame.rgb,
            })
            .collect::<Vec<_>>();
        let projection = project_sampled_video(
            &sampled,
            decoded.audio_samples.as_deref(),
            AUDIO_SAMPLE_RATE_HZ,
            0x5eed,
            8,
        )
        .unwrap();
        let _ = fs::remove_file(&path);

        assert!(!decoded.frames.is_empty());
        assert!(decoded.frames.len() <= MAX_DECODED_VIDEO_FRAMES);
        assert!(decoded.frames.iter().all(|frame| {
            frame.rgb.width() == DECODED_VIDEO_FRAME_SIDE
                && frame.rgb.height() == DECODED_VIDEO_FRAME_SIDE
        }));
        assert!(decoded
            .frames
            .windows(2)
            .all(|pair| pair[0].timestamp_seconds < pair[1].timestamp_seconds));
        assert!(decoded
            .audio_samples
            .as_ref()
            .is_some_and(|samples| !samples.is_empty()));
        assert!(projection.tokens.len() <= crate::multimodal::MAX_MULTIMODAL_TOKENS);
        assert!(projection
            .tokens
            .iter()
            .any(|token| { token.modality == crate::multimodal::InputModality::VideoFramePatch }));
        assert!(projection
            .tokens
            .iter()
            .any(|token| { token.modality == crate::multimodal::InputModality::AudioChunk }));
    }

    #[test]
    fn media_file_and_stream_limits_reject_oversized_duration_dimensions_and_rates() {
        let oversized = temporary_path("oversized.wav");
        File::create(&oversized)
            .unwrap()
            .set_len(MAX_MEDIA_FILE_BYTES + 1)
            .unwrap();
        assert!(validate_local_file(&oversized, MediaKind::Audio)
            .unwrap_err()
            .contains("50 MiB"));
        let _ = fs::remove_file(oversized);

        assert!(ensure_bounded_duration(MAX_MEDIA_DURATION_SECONDS + 0.01).is_err());
        assert!(ensure_bounded_duration(f64::NAN).is_err());
        assert!(validate_video_stream(
            1.0,
            VideoStreamInfo {
                width: 4096,
                height: 4096,
                frame_rate: 30.0,
            },
        )
        .is_err());
        assert!(validate_video_stream(
            1.0,
            VideoStreamInfo {
                width: 1920,
                height: 1080,
                frame_rate: 61.0,
            },
        )
        .is_err());
        assert!(validate_video_stream(
            30.1,
            VideoStreamInfo {
                width: 1920,
                height: 1080,
                frame_rate: 60.0,
            },
        )
        .is_err());
        assert!(
            MAX_AUDIO_SAMPLES as f64 / AUDIO_SAMPLE_RATE_HZ as f64 <= MAX_MEDIA_DURATION_SECONDS
        );
    }

    #[test]
    fn media_duration_uses_longest_reported_stream_or_container_duration() {
        assert_eq!(longest_known_duration(Some(1.0), Some(40.0)), Some(40.0));
        assert!(
            ensure_bounded_duration(longest_known_duration(Some(1.0), Some(40.0)).unwrap())
                .is_err()
        );
    }
}
