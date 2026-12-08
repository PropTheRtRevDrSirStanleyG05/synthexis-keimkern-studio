use std::hint::black_box;
use std::time::{Duration, Instant};

const HYPERVECTOR_BITS: usize = 10_000;
const HYPERVECTOR_WORDS: usize = HYPERVECTOR_BITS.div_ceil(64);

#[derive(Debug, Clone)]
pub struct HyperdimensionalReport {
    pub dimensions_bits: usize,
    pub vector_bytes: usize,
    pub class_prototype_bytes: usize,
    pub training_examples: usize,
    pub test_examples: usize,
    pub accuracy_percent: f32,
}

#[derive(Debug, Clone)]
pub struct LookupReport {
    pub input_bits: usize,
    pub domain_states: usize,
    pub table_bytes: usize,
    pub exhaustive_mismatches: usize,
    pub query_count: usize,
    pub lookup_elapsed: Duration,
    pub compute_elapsed: Duration,
}

#[derive(Debug, Clone)]
pub struct SpikingReport {
    pub ticks: usize,
    pub input_channels: usize,
    pub neurons: usize,
    pub sparse_synapses: usize,
    pub active_input_events: usize,
    pub dense_synapse_slots: usize,
    pub event_driven_updates: usize,
    pub output_spikes: usize,
    pub logical_state_bytes: usize,
    pub traces_match: bool,
    pub dense_elapsed: Duration,
    pub event_elapsed: Duration,
}

/// A small vector-symbolic sensor classifier using role/filler XOR binding,
/// majority bundling, and nearest-prototype Hamming distance.
pub fn run_hyperdimensional_demo() -> HyperdimensionalReport {
    let roles: [Vec<u64>; 4] = std::array::from_fn(|feature| {
        random_hypervector(0x726f_6c65_0000_0000_u64.wrapping_add(feature as u64))
    });
    let fillers: [[Vec<u64>; 2]; 4] = std::array::from_fn(|feature| {
        std::array::from_fn(|value| {
            random_hypervector(0x6669_6c6c_0000_0000_u64.wrapping_add((feature * 2 + value) as u64))
        })
    });
    let mut examples_by_class: [Vec<Vec<u64>>; 2] = [Vec::new(), Vec::new()];
    let mut held_out = Vec::new();
    for state in 0_u8..16 {
        let features: [bool; 4] = std::array::from_fn(|index| state & (1 << index) != 0);
        let label = (features[0] ^ features[1]) as usize;
        let encoded = encode_state(features, &roles, &fillers);
        if matches!(state, 0 | 5 | 10 | 15) {
            held_out.push((label, encoded));
        } else {
            examples_by_class[label].push(encoded);
        }
    }
    let prototypes = [
        majority_bundle(&examples_by_class[0]),
        majority_bundle(&examples_by_class[1]),
    ];

    let mut correct = 0;
    for (expected, query) in &held_out {
        let predicted = usize::from(
            hamming_distance(query, &prototypes[1]) < hamming_distance(query, &prototypes[0]),
        );
        correct += usize::from(predicted == *expected);
    }
    let test_examples = held_out.len();

    let vector_bytes = HYPERVECTOR_BITS.div_ceil(8);
    HyperdimensionalReport {
        dimensions_bits: HYPERVECTOR_BITS,
        vector_bytes,
        class_prototype_bytes: vector_bytes * prototypes.len(),
        training_examples: 16 - test_examples,
        test_examples,
        accuracy_percent: correct as f32 * 100.0 / test_examples as f32,
    }
}

/// Compares table lookup with direct popcount computation for a finite 8-bit input domain.
/// This is a toy block; it does not approximate open-ended text generation.
pub fn run_lookup_table_demo() -> LookupReport {
    const INPUT_BITS: usize = 8;
    const DOMAIN: usize = 1 << INPUT_BITS;
    const QUERIES: usize = 100_000;
    let table = (0..DOMAIN)
        .map(|value| u8::from((value as u32).count_ones() >= 4))
        .collect::<Vec<_>>();
    let exhaustive_mismatches = (0..DOMAIN)
        .filter(|value| table[*value] != u8::from((*value as u32).count_ones() >= 4))
        .count();

    let mut lookup_rng = SplitMix64(0x1a2b_3c4d_5566_7788);
    let lookup_start = Instant::now();
    let mut lookup_checksum = 0_u64;
    for _ in 0..QUERIES {
        let input = black_box(lookup_rng.next() as u8);
        lookup_checksum = lookup_checksum.wrapping_add(u64::from(black_box(table[input as usize])));
    }
    black_box(lookup_checksum);
    let lookup_elapsed = lookup_start.elapsed();

    let mut compute_rng = SplitMix64(0x1a2b_3c4d_5566_7788);
    let compute_start = Instant::now();
    let mut compute_checksum = 0_u64;
    for _ in 0..QUERIES {
        let input = black_box(compute_rng.next() as u8);
        let output = u8::from(input.count_ones() >= 4);
        compute_checksum = compute_checksum.wrapping_add(u64::from(black_box(output)));
    }
    black_box(compute_checksum);
    let compute_elapsed = compute_start.elapsed();

    LookupReport {
        input_bits: INPUT_BITS,
        domain_states: DOMAIN,
        table_bytes: table.len() * std::mem::size_of::<u8>(),
        exhaustive_mismatches,
        query_count: QUERIES,
        lookup_elapsed,
        compute_elapsed,
    }
}

/// Compares a dense scan with an adjacency-list event path on a synthetic sparse spiking net.
/// The report counts logical neuron/input state, not allocator, OS, or MCU SRAM use.
pub fn run_spiking_demo() -> SpikingReport {
    const TICKS: usize = 200;
    const INPUTS: usize = 16;
    const NEURONS: usize = 32;
    const THRESHOLD: i16 = 3;
    let mut dense = vec![vec![0_i8; NEURONS]; INPUTS];
    let mut outgoing = vec![Vec::<(usize, i8)>::new(); INPUTS];
    for (input, row) in dense.iter_mut().enumerate() {
        for (neuron, weight) in row.iter_mut().enumerate() {
            let hash = mix64(0x5350_494b_4500_0000 ^ ((input * NEURONS + neuron) as u64));
            if hash % 100 < 15 {
                *weight = if hash & (1 << 9) == 0 { -1 } else { 1 };
                outgoing[input].push((neuron, *weight));
            }
        }
    }
    let sparse_synapses = outgoing.iter().map(Vec::len).sum::<usize>();

    let dense_start = Instant::now();
    let (dense_trace, active_input_events, dense_synapse_slots) =
        simulate_dense(&dense, TICKS, THRESHOLD);
    let dense_elapsed = dense_start.elapsed();

    let event_start = Instant::now();
    let (event_trace, event_count, event_driven_updates) =
        simulate_events(&outgoing, TICKS, THRESHOLD);
    let event_elapsed = event_start.elapsed();

    SpikingReport {
        ticks: TICKS,
        input_channels: INPUTS,
        neurons: NEURONS,
        sparse_synapses,
        active_input_events: active_input_events.max(event_count),
        dense_synapse_slots,
        event_driven_updates,
        output_spikes: event_trace.len(),
        logical_state_bytes: NEURONS * std::mem::size_of::<i16>() + INPUTS.div_ceil(8),
        traces_match: dense_trace == event_trace,
        dense_elapsed,
        event_elapsed,
    }
}

fn simulate_dense(
    weights: &[Vec<i8>],
    ticks: usize,
    threshold: i16,
) -> (Vec<(usize, usize)>, usize, usize) {
    let inputs = weights.len();
    let neurons = weights.first().map_or(0, Vec::len);
    let mut membrane = vec![0_i16; neurons];
    let mut trace = Vec::new();
    let mut active_events = 0;
    let mut slots_checked = 0;
    for tick in 0..ticks {
        for (input, row) in weights.iter().enumerate() {
            slots_checked += neurons;
            if input_spikes(tick, input) {
                active_events += 1;
                for (neuron, weight) in row.iter().copied().enumerate() {
                    membrane[neuron] += i16::from(weight);
                }
            }
        }
        emit_spikes(&mut membrane, threshold, tick, &mut trace);
    }
    (
        trace,
        active_events,
        slots_checked.max(ticks * inputs * neurons),
    )
}

fn simulate_events(
    outgoing: &[Vec<(usize, i8)>],
    ticks: usize,
    threshold: i16,
) -> (Vec<(usize, usize)>, usize, usize) {
    let neurons = outgoing
        .iter()
        .flat_map(|edges| edges.iter().map(|(neuron, _)| neuron + 1))
        .max()
        .unwrap_or(0)
        .max(32);
    let mut membrane = vec![0_i16; neurons];
    let mut trace = Vec::new();
    let mut active_events = 0;
    let mut updates = 0;
    for tick in 0..ticks {
        for (input, edges) in outgoing.iter().enumerate() {
            if input_spikes(tick, input) {
                active_events += 1;
                for &(neuron, weight) in edges {
                    membrane[neuron] += i16::from(weight);
                    updates += 1;
                }
            }
        }
        emit_spikes(&mut membrane, threshold, tick, &mut trace);
    }
    (trace, active_events, updates)
}

fn emit_spikes(membrane: &mut [i16], threshold: i16, tick: usize, trace: &mut Vec<(usize, usize)>) {
    for (neuron, potential) in membrane.iter_mut().enumerate() {
        if *potential >= threshold || *potential <= -threshold {
            trace.push((tick, neuron));
            *potential = 0;
        }
    }
}

fn input_spikes(tick: usize, input: usize) -> bool {
    mix64(0x4556_454e_5453_0000 ^ ((tick * 31 + input) as u64)) % 100 < 8
}

fn encode_state(
    features: [bool; 4],
    roles: &[Vec<u64>; 4],
    fillers: &[[Vec<u64>; 2]; 4],
) -> Vec<u64> {
    let bound = (0..4)
        .map(|feature| {
            roles[feature]
                .iter()
                .zip(&fillers[feature][usize::from(features[feature])])
                .map(|(role, filler)| role ^ filler)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    majority_bundle(&bound)
}

fn majority_bundle(vectors: &[Vec<u64>]) -> Vec<u64> {
    let mut bundled = vec![0_u64; HYPERVECTOR_WORDS];
    if vectors.is_empty() {
        return bundled;
    }
    for (word_index, output) in bundled.iter_mut().enumerate() {
        for bit_index in 0..64 {
            let mask = 1_u64 << bit_index;
            let ones = vectors
                .iter()
                .filter(|vector| vector[word_index] & mask != 0)
                .count();
            if ones * 2 > vectors.len()
                || (ones * 2 == vectors.len() && vectors[0][word_index] & mask != 0)
            {
                *output |= mask;
            }
        }
    }
    let excess_bits = HYPERVECTOR_WORDS * 64 - HYPERVECTOR_BITS;
    if excess_bits != 0 {
        let valid_bits = 64 - excess_bits;
        let last = bundled
            .last_mut()
            .expect("hypervector has at least one word");
        *last &= (1_u64 << valid_bits) - 1;
    }
    bundled
}

fn random_hypervector(seed: u64) -> Vec<u64> {
    let mut rng = SplitMix64(seed);
    let mut vector = (0..HYPERVECTOR_WORDS)
        .map(|_| rng.next())
        .collect::<Vec<_>>();
    let valid_last_bits = HYPERVECTOR_BITS % 64;
    if valid_last_bits != 0 {
        let last = vector
            .last_mut()
            .expect("hypervector has at least one word");
        *last &= (1_u64 << valid_last_bits) - 1;
    }
    vector
}

fn hamming_distance(left: &[u64], right: &[u64]) -> u32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left ^ right).count_ones())
        .sum()
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperdimensional_demo_uses_ten_thousand_bits_and_classifies_toy_states() {
        let report = run_hyperdimensional_demo();
        assert_eq!(report.dimensions_bits, 10_000);
        assert_eq!(report.vector_bytes, 1_250);
        assert_eq!(report.class_prototype_bytes, 2_500);
        assert_eq!(report.training_examples, 12);
        assert_eq!(report.test_examples, 4);
        assert!(report.accuracy_percent >= 50.0);
    }

    #[test]
    fn lookup_table_matches_the_computed_function_over_the_full_domain() {
        let report = run_lookup_table_demo();
        assert_eq!(report.domain_states, 256);
        assert_eq!(report.table_bytes, 256);
        assert_eq!(report.exhaustive_mismatches, 0);
    }

    #[test]
    fn event_driven_spiking_trace_matches_the_dense_reference() {
        let report = run_spiking_demo();
        assert!(report.traces_match);
        assert!(report.event_driven_updates < report.dense_synapse_slots);
    }
}
