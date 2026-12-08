use crate::procedural::{pack_seeded_ternary, unpack_trit, SeededTernaryLinear};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct MicroMoeReport {
    pub expert_count: usize,
    pub requests: usize,
    pub selected_experts: Vec<usize>,
    pub bytes_per_expert: usize,
    pub total_expert_file_bytes: usize,
    pub max_application_expert_buffer_bytes: usize,
    pub max_output_difference: f32,
    pub elapsed: std::time::Duration,
}

struct TemporaryExperts(PathBuf);

impl TemporaryExperts {
    fn create() -> Result<(Self, File), String> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "seedcore-experts-{}-{nonce}.bin",
            std::process::id()
        ));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("Could not create temporary expert file: {error}"))?;
        Ok((Self(path), file))
    }
}

impl Drop for TemporaryExperts {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Demonstrates a deterministic router loading one packed ternary expert at a time from disk.
/// It uses ordinary CPU file reads, not a trained MoE, DMA, or GPU cache transfer.
pub fn run_micro_moe_demo() -> Result<MicroMoeReport, String> {
    const EXPERTS: usize = 4;
    const INPUT_WIDTH: usize = 16;
    const OUTPUT_WIDTH: usize = 8;
    const SEED_BASE: u64 = 0x4d4f_4500_0000_0000;
    let weight_count = INPUT_WIDTH * OUTPUT_WIDTH;
    let bytes_per_expert = weight_count.div_ceil(5);
    let total_expert_file_bytes = EXPERTS * bytes_per_expert;
    let (temporary_file, mut writer) = TemporaryExperts::create()?;

    for expert in 0..EXPERTS {
        let packed = pack_seeded_ternary(SEED_BASE.wrapping_add(expert as u64), weight_count);
        writer
            .write_all(&packed)
            .map_err(|error| format!("Could not write packed expert: {error}"))?;
    }
    writer
        .sync_all()
        .map_err(|error| format!("Could not flush packed experts: {error}"))?;
    drop(writer);

    let requests = [vec![0.5_f32; INPUT_WIDTH], {
        let mut input = vec![0.5_f32; INPUT_WIDTH];
        input[0] = -0.5;
        input
    }];
    let start = Instant::now();
    let mut file = File::open(&temporary_file.0)
        .map_err(|error| format!("Could not reopen packed experts: {error}"))?;
    let mut selected_experts = Vec::with_capacity(requests.len());
    let mut max_application_expert_buffer_bytes = 0;
    let mut max_output_difference = 0.0_f32;

    for input in &requests {
        let expert = route_top_one(input);
        selected_experts.push(expert);
        let mut packed = vec![0_u8; bytes_per_expert];
        file.seek(SeekFrom::Start((expert * bytes_per_expert) as u64))
            .and_then(|_| file.read_exact(&mut packed))
            .map_err(|error| format!("Could not read selected expert {expert}: {error}"))?;
        max_application_expert_buffer_bytes = max_application_expert_buffer_bytes.max(packed.len());
        let output = infer_packed(input, OUTPUT_WIDTH, &packed)?;
        let reference = SeededTernaryLinear::new(
            INPUT_WIDTH,
            OUTPUT_WIDTH,
            SEED_BASE.wrapping_add(expert as u64),
        )
        .forward(input)?;
        max_output_difference = max_output_difference.max(
            output
                .iter()
                .zip(reference)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f32, f32::max),
        );
    }

    Ok(MicroMoeReport {
        expert_count: EXPERTS,
        requests: requests.len(),
        selected_experts,
        bytes_per_expert,
        total_expert_file_bytes,
        max_application_expert_buffer_bytes,
        max_output_difference,
        elapsed: start.elapsed(),
    })
}

fn route_top_one(input: &[f32]) -> usize {
    usize::from(input.first().copied().unwrap_or_default() < 0.0)
}

fn infer_packed(input: &[f32], output_width: usize, packed: &[u8]) -> Result<Vec<f32>, String> {
    if packed.len() != input.len().saturating_mul(output_width).div_ceil(5) {
        return Err("Packed expert has an unexpected byte length.".to_string());
    }
    let mut output = vec![0.0_f32; output_width];
    for (row, value) in input.iter().copied().enumerate() {
        for (column, sum) in output.iter_mut().enumerate() {
            let index = row * output_width + column;
            *sum += value * unpack_trit(packed, index)? as f32;
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_and_reads_only_the_selected_expert_with_matching_output() {
        let report = run_micro_moe_demo().unwrap();
        assert_eq!(report.expert_count, 4);
        assert_eq!(report.requests, 2);
        assert_eq!(report.selected_experts, vec![0, 1]);
        assert_eq!(
            report.max_application_expert_buffer_bytes,
            report.bytes_per_expert
        );
        assert_eq!(report.max_output_difference, 0.0);
        assert_eq!(
            report.total_expert_file_bytes,
            report.expert_count * report.bytes_per_expert
        );
    }
}
