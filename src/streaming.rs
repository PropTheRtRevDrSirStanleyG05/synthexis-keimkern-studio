use crate::procedural::pack_seeded_ternary;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const LAYER_COUNT: usize = 8;
const WEIGHTS_PER_LAYER: usize = 1_048_576;
const TRITS_PER_BYTE: usize = 5;

#[derive(Debug, Clone)]
pub struct StreamingReport {
    pub layer_count: usize,
    pub weights_per_layer: usize,
    pub bytes_per_layer: usize,
    pub total_file_bytes: usize,
    pub max_application_layer_buffer_bytes: usize,
    pub elapsed: std::time::Duration,
    pub checksum: u64,
}

struct TemporaryLayerFile(PathBuf);

impl TemporaryLayerFile {
    fn create() -> Result<(Self, File), String> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "seedcore-layer-stream-{}-{nonce}.bin",
            std::process::id()
        ));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("Could not create temporary layer file: {error}"))?;
        Ok((Self(path), file))
    }
}

impl Drop for TemporaryLayerFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Writes packed ternary layers to a temporary model file, then reads them in order.
/// A rendezvous channel lets one worker read the next layer while the caller touches the
/// current one; at most two application-owned layer buffers are live at once. OS page cache,
/// thread stacks, allocator/runtime overhead, and the source file on disk are not counted.
pub fn run_layer_streaming_demo() -> Result<StreamingReport, String> {
    let bytes_per_layer = WEIGHTS_PER_LAYER.div_ceil(TRITS_PER_BYTE);
    let (temporary_file, mut writer) = TemporaryLayerFile::create()?;
    for layer_index in 0..LAYER_COUNT {
        let seed = 0x5172_0000_0000_0000_u64.wrapping_add(layer_index as u64);
        let packed = pack_seeded_ternary(seed, WEIGHTS_PER_LAYER);
        writer
            .write_all(&packed)
            .map_err(|error| format!("Could not write temporary layer: {error}"))?;
    }
    writer
        .sync_all()
        .map_err(|error| format!("Could not flush temporary layer file: {error}"))?;
    drop(writer);

    let file = File::open(&temporary_file.0)
        .map_err(|error| format!("Could not reopen temporary layer file: {error}"))?;
    let total_file_bytes = LAYER_COUNT * bytes_per_layer;
    let (sender, receiver) = mpsc::sync_channel::<Result<(usize, Vec<u8>), String>>(0);
    let reader = thread::Builder::new()
        .name("seedcore-layer-prefetch".to_string())
        .spawn(move || -> Result<(), String> {
            let mut file = file;
            for layer_index in 0..LAYER_COUNT {
                let mut buffer = vec![0_u8; bytes_per_layer];
                if let Err(error) = file.read_exact(&mut buffer) {
                    let _ =
                        sender.send(Err(format!("Could not read layer {layer_index}: {error}")));
                    return Err(format!("Could not read layer {layer_index}: {error}"));
                }
                if sender.send(Ok((layer_index, buffer))).is_err() {
                    return Err(
                        "Layer consumer stopped before the stream was complete.".to_string()
                    );
                }
            }
            Ok(())
        })
        .map_err(|error| format!("Could not start layer prefetch thread: {error}"))?;

    let start = Instant::now();
    let streamed = (|| -> Result<u64, String> {
        let mut checksum = 0xcbf2_9ce4_8422_2325_u64;
        for expected_layer in 0..LAYER_COUNT {
            let message = receiver
                .recv()
                .map_err(|error| format!("Layer prefetch thread stopped: {error}"))?;
            let (layer_index, buffer) = message?;
            if layer_index != expected_layer || buffer.len() != bytes_per_layer {
                return Err(
                    "Layer stream order or size did not match the model layout.".to_string()
                );
            }
            for byte in buffer {
                checksum = (checksum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        Ok(checksum)
    })();
    let elapsed = start.elapsed();
    let reader_result = reader
        .join()
        .map_err(|_| "Layer prefetch thread panicked.".to_string())?;
    let checksum = streamed?;
    reader_result?;

    Ok(StreamingReport {
        layer_count: LAYER_COUNT,
        weights_per_layer: WEIGHTS_PER_LAYER,
        bytes_per_layer,
        total_file_bytes,
        max_application_layer_buffer_bytes: bytes_per_layer * 2,
        elapsed,
        checksum,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_prefetch_reads_every_layer_and_keeps_the_checksum_nonzero() {
        let report = run_layer_streaming_demo().unwrap();
        assert_eq!(report.layer_count, LAYER_COUNT);
        assert_eq!(
            report.total_file_bytes,
            report.layer_count * report.bytes_per_layer
        );
        assert_eq!(
            report.max_application_layer_buffer_bytes,
            report.bytes_per_layer * 2
        );
        assert_ne!(report.checksum, 0);
    }
}
