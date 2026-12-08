#[derive(Debug, Clone)]
pub struct ReservoirReport {
    pub rule: u8,
    pub cells: usize,
    pub training_examples: usize,
    pub test_examples: usize,
    pub train_accuracy_percent: f32,
    pub test_accuracy_percent: f32,
    pub unique_reservoir_states: usize,
    pub readout_parameter_count: usize,
}

const CELLS: usize = 64;
const RULE_110: u8 = 110;

/// Projects short four-bit sequences through a fixed Rule 110 cellular automaton,
/// then fits a small perceptron readout on a deterministic training split.
pub fn run_rule110_reservoir_demo() -> ReservoirReport {
    let samples = (0_u8..16)
        .map(|sequence| {
            let state = reservoir_state(sequence);
            let target = sequence.count_ones() % 2 == 1;
            (sequence, state, target)
        })
        .collect::<Vec<_>>();
    let training = samples
        .iter()
        .filter(|(sequence, _, _)| sequence % 4 != 0)
        .collect::<Vec<_>>();
    let testing = samples
        .iter()
        .filter(|(sequence, _, _)| sequence % 4 == 0)
        .collect::<Vec<_>>();
    let (weights, bias) = train_readout(&training);
    let train_correct = training
        .iter()
        .filter(|(_, state, target)| predict(state, &weights, bias) == *target)
        .count();
    let test_correct = testing
        .iter()
        .filter(|(_, state, target)| predict(state, &weights, bias) == *target)
        .count();
    let unique_reservoir_states = samples
        .iter()
        .map(|(_, state, _)| *state)
        .collect::<std::collections::HashSet<_>>()
        .len();

    ReservoirReport {
        rule: RULE_110,
        cells: CELLS,
        training_examples: training.len(),
        test_examples: testing.len(),
        train_accuracy_percent: train_correct as f32 * 100.0 / training.len() as f32,
        test_accuracy_percent: test_correct as f32 * 100.0 / testing.len() as f32,
        unique_reservoir_states,
        readout_parameter_count: CELLS + 1,
    }
}

fn reservoir_state(sequence: u8) -> u64 {
    let mut state = 0x8f31_2a6d_c405_79b2_u64;
    for time in 0..4 {
        if sequence & (1 << time) != 0 {
            state ^= 1_u64 << ((time * 13 + 7) % CELLS);
        }
        for _ in 0..4 {
            state = rule110_step(state);
        }
    }
    state
}

fn rule110_step(state: u64) -> u64 {
    let mut next = 0_u64;
    for cell in 0..CELLS {
        let left = (state >> ((cell + CELLS - 1) % CELLS)) & 1;
        let center = (state >> cell) & 1;
        let right = (state >> ((cell + 1) % CELLS)) & 1;
        let neighborhood = ((left << 2) | (center << 1) | right) as u8;
        if rule110_output(neighborhood) {
            next |= 1_u64 << cell;
        }
    }
    next
}

fn rule110_output(neighborhood: u8) -> bool {
    (RULE_110 >> neighborhood) & 1 != 0
}

fn train_readout(training: &[&(u8, u64, bool)]) -> ([i32; CELLS], i32) {
    let mut weights = [0_i32; CELLS];
    let mut bias = 0_i32;
    for _ in 0..128 {
        let mut errors = 0;
        for (_, state, target) in training {
            let prediction = predict(state, &weights, bias);
            if prediction != *target {
                let direction = if *target { 1 } else { -1 };
                for (cell, weight) in weights.iter_mut().enumerate() {
                    let feature = if state & (1_u64 << cell) != 0 { 1 } else { -1 };
                    *weight += direction * feature;
                }
                bias += direction;
                errors += 1;
            }
        }
        if errors == 0 {
            break;
        }
    }
    (weights, bias)
}

fn predict(state: &u64, weights: &[i32; CELLS], bias: i32) -> bool {
    let score = weights
        .iter()
        .enumerate()
        .map(|(cell, weight)| {
            let feature = if state & (1_u64 << cell) != 0 { 1 } else { -1 };
            weight * feature
        })
        .sum::<i32>()
        + bias;
    score > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_110_matches_its_eight_neighborhoods() {
        let expected = [false, true, true, true, false, true, true, false];
        for (neighborhood, output) in expected.into_iter().enumerate() {
            assert_eq!(rule110_output(neighborhood as u8), output);
        }
    }

    #[test]
    fn reservoir_uses_fixed_state_and_reports_held_out_sequences() {
        let report = run_rule110_reservoir_demo();
        assert_eq!(report.rule, 110);
        assert_eq!(report.cells, 64);
        assert_eq!(report.training_examples, 12);
        assert_eq!(report.test_examples, 4);
        assert_eq!(report.readout_parameter_count, 65);
        assert!(report.unique_reservoir_states > 1);
        assert!((0.0..=100.0).contains(&report.test_accuracy_percent));
    }
}
