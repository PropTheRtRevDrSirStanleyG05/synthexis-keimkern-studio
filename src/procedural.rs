use std::hint::black_box;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct BenchmarkReport {
    pub input_width: usize,
    pub output_width: usize,
    pub generated_weight_count: usize,
    pub seed_payload_bytes: usize,
    pub packed_ternary_weight_bytes: usize,
    pub dense_f32_weight_bytes: usize,
    pub activation_payload_bytes: usize,
    pub procedural_elapsed: Duration,
    pub packed_ternary_elapsed: Duration,
    pub materialized_elapsed: Duration,
    pub maximum_output_difference: f32,
    pub maximum_packed_output_difference: f32,
}

#[derive(Debug, Clone)]
pub struct SeedTrainingReport {
    pub search_seed: u64,
    pub initial_best_loss: f32,
    pub final_loss: f32,
    pub final_accuracy_percent: f32,
    pub best_loss_by_generation: Vec<f32>,
    pub generations: usize,
    pub candidate_evaluations: usize,
    pub seed_count: usize,
    pub seed_payload_bytes: usize,
    pub expanded_weight_count: usize,
    pub best_seeds: [u64; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct SeededTernaryLinear {
    pub input_width: usize,
    pub output_width: usize,
    pub seed: u64,
}

impl SeededTernaryLinear {
    pub fn new(input_width: usize, output_width: usize, seed: u64) -> Self {
        Self {
            input_width,
            output_width,
            seed,
        }
    }

    pub fn parameter_bytes(&self) -> usize {
        std::mem::size_of::<u64>()
    }

    pub fn dense_f32_weight_bytes(&self) -> usize {
        self.input_width
            .saturating_mul(self.output_width)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    pub fn generated_weight(&self, row: usize, column: usize) -> f32 {
        debug_assert!(row < self.input_width && column < self.output_width);
        ternary_weight(
            self.seed,
            row.saturating_mul(self.output_width).saturating_add(column),
        ) as f32
    }

    /// Multiplies by deterministic ternary weights without allocating the dense matrix.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let mut output = vec![0.0_f32; self.output_width];
        for (row, input_value) in input.iter().copied().enumerate() {
            for (column, output_value) in output.iter_mut().enumerate() {
                *output_value += input_value * self.generated_weight(row, column);
            }
        }
        Ok(output)
    }

    pub fn materialize_f32(&self) -> Vec<f32> {
        (0..self.input_width)
            .flat_map(|row| {
                (0..self.output_width).map(move |column| self.generated_weight(row, column))
            })
            .collect()
    }

    fn forward_packed(&self, input: &[f32], packed: &[u8]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let weight_count = self.input_width.saturating_mul(self.output_width);
        if packed.len() != weight_count.div_ceil(5) {
            return Err("Packed ternary payload has an unexpected length.".to_string());
        }
        let mut output = vec![0.0_f32; self.output_width];
        for (row, input_value) in input.iter().copied().enumerate() {
            for (column, output_value) in output.iter_mut().enumerate() {
                let index = row * self.output_width + column;
                *output_value += input_value * unpack_trit(packed, index)? as f32;
            }
        }
        Ok(output)
    }
}

/// Pack five ternary values into one byte using base-3 digits. The theoretical alphabet
/// needs log2(3) ≈ 1.585 bits per weight; this simple codec uses 1.6 bits per weight.
pub fn pack_seeded_ternary(seed: u64, weight_count: usize) -> Vec<u8> {
    let mut packed = Vec::with_capacity(weight_count.div_ceil(5));
    for group_start in (0..weight_count).step_by(5) {
        let mut encoded = 0_u16;
        let mut place_value = 1_u16;
        for offset in 0..5 {
            let index = group_start + offset;
            let weight = if index < weight_count {
                ternary_weight(seed, index)
            } else {
                0
            };
            encoded += (weight + 1) as u16 * place_value;
            place_value *= 3;
        }
        packed.push(encoded as u8);
    }
    packed
}

pub(crate) fn unpack_trit(packed: &[u8], index: usize) -> Result<i8, String> {
    let Some(&byte) = packed.get(index / 5) else {
        return Err("Packed ternary payload ended before all weights were decoded.".to_string());
    };
    let encoded = u16::from(byte);
    if encoded >= 243 {
        return Err("Packed ternary byte is outside the valid five-trit code range.".to_string());
    }
    let place_value = 3_u16.pow((index % 5) as u32);
    Ok(((encoded / place_value) % 3) as i8 - 1)
}

/// Demonstrate that regenerating weights produces the same linear result as a stored matrix.
/// Reported sizes count only the model parameters and active input/output vectors, not the OS,
/// Rust runtime, allocator, code, or other process memory.
pub fn run_weight_benchmark() -> Result<BenchmarkReport, String> {
    let input_width = 256;
    let output_width = 192;
    let seed = 0x5eed_cafe_77aa_1234;
    let layer = SeededTernaryLinear::new(input_width, output_width, seed);
    let input = (0..input_width)
        .map(|index| ((index as f32 * 0.017).sin() * 0.75) + 0.1)
        .collect::<Vec<_>>();
    let dense = layer.materialize_f32();
    let packed = pack_seeded_ternary(seed, input_width * output_width);
    let repetitions = 8;

    let procedural_start = Instant::now();
    let mut procedural_output = Vec::new();
    for _ in 0..repetitions {
        procedural_output = layer.forward(black_box(&input))?;
        black_box(&procedural_output);
    }
    let procedural_elapsed = procedural_start.elapsed();

    let packed_start = Instant::now();
    let mut packed_output = Vec::new();
    for _ in 0..repetitions {
        packed_output = layer.forward_packed(black_box(&input), black_box(&packed))?;
        black_box(&packed_output);
    }
    let packed_ternary_elapsed = packed_start.elapsed();

    let materialized_start = Instant::now();
    let mut materialized_output = vec![0.0_f32; output_width];
    for _ in 0..repetitions {
        materialized_output.fill(0.0);
        for (row, input_value) in input.iter().copied().enumerate() {
            let start = row * output_width;
            for (column, output_value) in materialized_output.iter_mut().enumerate() {
                *output_value += input_value * dense[start + column];
            }
        }
        black_box(&materialized_output);
    }
    let materialized_elapsed = materialized_start.elapsed();
    let maximum_output_difference = procedural_output
        .iter()
        .zip(&materialized_output)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    let maximum_packed_output_difference = packed_output
        .iter()
        .zip(&materialized_output)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);

    Ok(BenchmarkReport {
        input_width,
        output_width,
        generated_weight_count: input_width * output_width,
        seed_payload_bytes: layer.parameter_bytes(),
        packed_ternary_weight_bytes: packed.len(),
        dense_f32_weight_bytes: layer.dense_f32_weight_bytes(),
        activation_payload_bytes: (input_width + output_width) * std::mem::size_of::<f32>(),
        procedural_elapsed,
        packed_ternary_elapsed,
        materialized_elapsed,
        maximum_output_difference,
        maximum_packed_output_difference,
    })
}

/// Optimize a tiny 2-8-1 ternary network on the four XOR examples by mutating only three seeds.
/// This is a research demonstration of seed-space search, not a language-model training recipe.
pub fn train_xor_with_seed_search() -> SeedTrainingReport {
    const POPULATION: usize = 48;
    const ELITE: usize = 8;
    const GENERATIONS: usize = 80;

    const SEARCH_SEED: u64 = 0x0bad_f00d_51ed_1234;
    let mut rng = SplitMix64::new(SEARCH_SEED);
    let mut population = (0..POPULATION)
        .map(|_| [rng.next(), rng.next(), rng.next()])
        .collect::<Vec<_>>();
    let initial_best_loss = population
        .iter()
        .map(|genome| xor_loss(*genome))
        .fold(f32::INFINITY, f32::min);
    let mut best = population[0];
    let mut best_loss = xor_loss(best);
    let mut candidate_evaluations = population.len();
    let mut completed_generations = 0;
    let mut best_loss_by_generation = Vec::with_capacity(GENERATIONS);

    for generation in 0..GENERATIONS {
        population.sort_by(|left, right| xor_loss(*left).total_cmp(&xor_loss(*right)));
        if xor_loss(population[0]) < best_loss {
            best = population[0];
            best_loss = xor_loss(best);
        }
        completed_generations = generation + 1;
        best_loss_by_generation.push(best_loss);
        if best_loss <= 0.001 {
            break;
        }

        let mut next_population = population.iter().take(ELITE).copied().collect::<Vec<_>>();
        while next_population.len() < POPULATION {
            if next_population.len() % 8 == 7 {
                next_population.push([rng.next(), rng.next(), rng.next()]);
                continue;
            }
            let parent = population[rng.index(ELITE)];
            next_population.push(mutate(parent, &mut rng));
        }
        candidate_evaluations += next_population.len() - ELITE;
        population = next_population;
    }
    let (final_loss, final_accuracy_percent) = xor_metrics(best);
    SeedTrainingReport {
        search_seed: SEARCH_SEED,
        initial_best_loss,
        final_loss,
        final_accuracy_percent,
        best_loss_by_generation,
        generations: completed_generations,
        candidate_evaluations,
        seed_count: best.len(),
        seed_payload_bytes: best.len() * std::mem::size_of::<u64>(),
        expanded_weight_count: 2 * 8 + 8,
        best_seeds: best,
    }
}

fn mutate(mut genome: [u64; 3], rng: &mut SplitMix64) -> [u64; 3] {
    for seed in &mut genome {
        let flips = 1 + rng.index(5);
        for _ in 0..flips {
            *seed ^= 1_u64 << rng.index(64);
        }
    }
    genome
}

fn xor_loss(genome: [u64; 3]) -> f32 {
    xor_metrics(genome).0
}

fn xor_metrics(genome: [u64; 3]) -> (f32, f32) {
    let examples = [
        ([-1.0, -1.0], -1.0),
        ([-1.0, 1.0], 1.0),
        ([1.0, -1.0], 1.0),
        ([1.0, 1.0], -1.0),
    ];
    let mut squared_error = 0.0_f32;
    let mut correct = 0_usize;
    for (input, expected) in examples {
        let predicted = xor_network(genome, input);
        squared_error += (predicted - expected).powi(2);
        if predicted.signum() == expected.signum() {
            correct += 1;
        }
    }
    (squared_error / examples.len() as f32, correct as f32 * 25.0)
}

fn xor_network(genome: [u64; 3], input: [f32; 2]) -> f32 {
    let hidden_width = 8;
    let mut hidden = [0.0_f32; 8];
    for (unit, activation) in hidden.iter_mut().enumerate() {
        let weighted_input = input
            .iter()
            .enumerate()
            .map(|(index, value)| {
                value * ternary_weight(genome[0], index * hidden_width + unit) as f32
            })
            .sum::<f32>();
        let bias = ternary_weight(genome[2], unit) as f32 * 0.35;
        *activation = (weighted_input + bias).tanh();
    }
    let output = hidden
        .iter()
        .enumerate()
        .map(|(index, value)| value * ternary_weight(genome[1], index) as f32)
        .sum::<f32>()
        + ternary_weight(genome[2], hidden_width) as f32 * 0.15;
    output.tanh()
}

fn ternary_weight(seed: u64, index: usize) -> i8 {
    match mix64(seed ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) % 3 {
        0 => -1,
        1 => 0,
        _ => 1,
    }
}

/// SplitMix64 finalizer shared by the procedural-weight demo and the live model readout.
#[inline]
pub(crate) fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_weights_are_deterministic_and_match_materialized_matrix() {
        let layer = SeededTernaryLinear::new(7, 5, 42);
        let input = [0.25, -0.5, 1.0, 0.0, 0.75, -0.2, 0.1];
        let generated = layer.forward(&input).unwrap();
        let materialized = layer.materialize_f32();
        let mut expected = vec![0.0_f32; layer.output_width];
        for (row, value) in input.into_iter().enumerate() {
            for (column, output) in expected.iter_mut().enumerate() {
                *output += value * materialized[row * layer.output_width + column];
            }
        }
        assert_eq!(generated, expected);
        assert_eq!(generated, layer.forward(&input).unwrap());
    }

    #[test]
    fn packed_ternary_round_trips_complete_and_partial_groups() {
        for weight_count in [1, 4, 5, 6, 17, 128] {
            let packed = pack_seeded_ternary(42, weight_count);
            assert_eq!(packed.len(), weight_count.div_ceil(5));
            for index in 0..weight_count {
                assert_eq!(
                    unpack_trit(&packed, index).unwrap(),
                    ternary_weight(42, index)
                );
            }
        }
    }

    #[test]
    fn procedural_payload_does_not_include_a_dense_matrix() {
        let layer = SeededTernaryLinear::new(256, 192, 42);
        assert_eq!(layer.parameter_bytes(), 8);
        assert_eq!(layer.dense_f32_weight_bytes(), 256 * 192 * 4);
    }

    #[test]
    fn xor_trainer_reports_seed_only_parameters_and_bounded_search() {
        let report = train_xor_with_seed_search();
        let repeated = train_xor_with_seed_search();
        assert_eq!(report.search_seed, 0x0bad_f00d_51ed_1234);
        assert_eq!(report.best_seeds, repeated.best_seeds);
        assert_eq!(
            report.best_loss_by_generation,
            repeated.best_loss_by_generation
        );
        assert_eq!(report.final_loss, repeated.final_loss);
        assert_eq!(report.seed_count, 3);
        assert_eq!(report.seed_payload_bytes, 24);
        assert_eq!(report.expanded_weight_count, 24);
        assert!(report.generations <= 80);
        assert_eq!(report.best_loss_by_generation.len(), report.generations);
        assert!(report
            .best_loss_by_generation
            .windows(2)
            .all(|pair| pair[1] <= pair[0]));
        assert!(report.candidate_evaluations >= 48);
        assert!((0.0..=100.0).contains(&report.final_accuracy_percent));
    }

    #[test]
    fn benchmark_procedural_and_dense_paths_produce_identical_results() {
        let report = run_weight_benchmark().unwrap();
        assert_eq!(report.generated_weight_count, 256 * 192);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(
            report.packed_ternary_weight_bytes,
            (256 * 192_usize).div_ceil(5)
        );
        assert_eq!(report.maximum_output_difference, 0.0);
        assert_eq!(report.maximum_packed_output_difference, 0.0);
    }

    #[test]
    fn rng_produces_different_states_and_index_is_bounded() {
        let mut rng = SplitMix64::new(7);
        let first = rng.next();
        let second = rng.next();
        assert_ne!(first, second);
        assert!(rng.index(5) < 5);
    }
}
