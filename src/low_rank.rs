pub const MAX_RUNNABLE_ADAPTER_RANK: usize = 8;
pub const MAX_RUNNABLE_ADAPTER_SEEDS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeededAdapterConfig {
    pub rank: usize,
    /// Number of independently initialized low-rank branches, not optimizer steps or RNG bits.
    pub seed_count: usize,
}

impl SeededAdapterConfig {
    pub fn validate_for(self, input_width: usize) -> Result<(), String> {
        if input_width == 0
            || !(1..=MAX_RUNNABLE_ADAPTER_RANK).contains(&self.rank)
            || self.rank > input_width
            || !(1..=MAX_RUNNABLE_ADAPTER_SEEDS).contains(&self.seed_count)
        {
            return Err(format!(
                "The runnable seeded adapter supports rank 1–{} (and no greater than its input width) with 1–{} branches.",
                MAX_RUNNABLE_ADAPTER_RANK, MAX_RUNNABLE_ADAPTER_SEEDS
            ));
        }
        Ok(())
    }
}

/// Project-defined multi-branch low-rank residual adapter.
///
/// Each branch contributes `B_s(A_s x) / (rank * seed_count)`. `A` is initialized
/// deterministically from the supplied master seed; `B` starts at zero. Both factors
/// are trainable. The seed count is the number of branches, not a claim about a
/// canonical Subspace-LoRA or MoSLoRA method.
#[derive(Debug, Clone, PartialEq)]
pub struct SeededLowRankAdapter {
    pub rank: usize,
    pub seed_count: usize,
    pub input_width: usize,
    pub output_width: usize,
    /// PRNG state used for deterministic A-factor initialization.
    pub initialization_seed: u64,
    /// Layout: [branch, rank, input_width].
    pub input_factors: Vec<f32>,
    /// Layout: [branch, output_width, rank].
    pub output_factors: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeededAdapterGradients {
    pub input_factors: Vec<f32>,
    pub output_factors: Vec<f32>,
    pub input: Vec<f32>,
}

impl SeededLowRankAdapter {
    pub fn new(
        master_seed: u64,
        input_width: usize,
        output_width: usize,
        config: SeededAdapterConfig,
    ) -> Result<Self, String> {
        config.validate_for(input_width)?;
        if output_width == 0 {
            return Err("The seeded adapter output width must be nonzero.".into());
        }
        let initialization_seed = mix64(master_seed ^ 0x5345_4544_4c4f_5241);
        let mut input_factors = Vec::with_capacity(config.seed_count * config.rank * input_width);
        for branch in 0..config.seed_count {
            let branch_seed =
                mix64(initialization_seed ^ (branch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            for index in 0..config.rank * input_width {
                let value =
                    ((mix64(branch_seed ^ index as u64) % 2001) as f32 / 1000.0 - 1.0) * 0.08;
                input_factors.push(value);
            }
        }
        let output_factors = vec![0.0; config.seed_count * output_width * config.rank];
        Ok(Self {
            rank: config.rank,
            seed_count: config.seed_count,
            input_width,
            output_width,
            initialization_seed,
            input_factors,
            output_factors,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.input_factors.len() + self.output_factors.len()
    }

    pub fn config(&self) -> SeededAdapterConfig {
        SeededAdapterConfig {
            rank: self.rank,
            seed_count: self.seed_count,
        }
    }

    pub fn validate(&self, expected_input: usize, expected_output: usize) -> Result<(), String> {
        self.config().validate_for(expected_input)?;
        if self.input_width != expected_input
            || self.output_width != expected_output
            || self.input_factors.len() != self.seed_count * self.rank * self.input_width
            || self.output_factors.len() != self.seed_count * self.output_width * self.rank
            || self
                .input_factors
                .iter()
                .chain(&self.output_factors)
                .any(|value| !value.is_finite())
        {
            return Err("Seeded adapter shape or values failed validation.".into());
        }
        Ok(())
    }

    /// Return the residual delta and the per-branch `A x` activations.
    pub fn forward(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(input.len(), self.input_width);
        let mut features = vec![0.0; self.seed_count * self.rank];
        for branch in 0..self.seed_count {
            for rank_index in 0..self.rank {
                let feature_index = branch * self.rank + rank_index;
                let factor_start = feature_index * self.input_width;
                features[feature_index] = self.input_factors
                    [factor_start..factor_start + self.input_width]
                    .iter()
                    .zip(input)
                    .map(|(factor, value)| factor * value)
                    .sum();
            }
        }
        let scale = 1.0 / (self.rank * self.seed_count) as f32;
        let mut delta = vec![0.0; self.output_width];
        for branch in 0..self.seed_count {
            for (output, delta_output) in delta.iter_mut().enumerate() {
                let factor_start = (branch * self.output_width + output) * self.rank;
                for rank_index in 0..self.rank {
                    *delta_output += scale
                        * self.output_factors[factor_start + rank_index]
                        * features[branch * self.rank + rank_index];
                }
            }
        }
        (delta, features)
    }

    pub fn backward(
        &self,
        input: &[f32],
        features: &[f32],
        output_gradient: &[f32],
    ) -> SeededAdapterGradients {
        assert_eq!(input.len(), self.input_width);
        assert_eq!(features.len(), self.seed_count * self.rank);
        assert_eq!(output_gradient.len(), self.output_width);
        let scale = 1.0 / (self.rank * self.seed_count) as f32;
        let mut input_factors = vec![0.0; self.input_factors.len()];
        let mut output_factors = vec![0.0; self.output_factors.len()];
        let mut input_gradient = vec![0.0; self.input_width];
        for branch in 0..self.seed_count {
            for rank_index in 0..self.rank {
                let feature_index = branch * self.rank + rank_index;
                let mut feature_gradient = 0.0;
                for (output, &gradient) in output_gradient.iter().enumerate() {
                    let output_index =
                        (branch * self.output_width + output) * self.rank + rank_index;
                    output_factors[output_index] = scale * gradient * features[feature_index];
                    feature_gradient += gradient * self.output_factors[output_index];
                }
                let input_factor_start = feature_index * self.input_width;
                for input_index in 0..self.input_width {
                    input_factors[input_factor_start + input_index] =
                        scale * feature_gradient * input[input_index];
                    input_gradient[input_index] += scale
                        * feature_gradient
                        * self.input_factors[input_factor_start + input_index];
                }
            }
        }
        SeededAdapterGradients {
            input_factors,
            output_factors,
            input: input_gradient,
        }
    }

    pub fn apply_gradients(&mut self, gradients: &SeededAdapterGradients, learning_rate: f32) {
        assert_eq!(self.input_factors.len(), gradients.input_factors.len());
        assert_eq!(self.output_factors.len(), gradients.output_factors.len());
        for (parameter, gradient) in self.input_factors.iter_mut().zip(&gradients.input_factors) {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
        for (parameter, gradient) in self
            .output_factors
            .iter_mut()
            .zip(&gradients.output_factors)
        {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
    }
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::{SeededAdapterConfig, SeededLowRankAdapter};

    fn adapter() -> SeededLowRankAdapter {
        let mut adapter = SeededLowRankAdapter::new(
            0x5eed,
            3,
            3,
            SeededAdapterConfig {
                rank: 2,
                seed_count: 2,
            },
        )
        .unwrap();
        for (index, value) in adapter.output_factors.iter_mut().enumerate() {
            *value = (index as f32 - 3.0) * 0.07;
        }
        adapter
    }

    fn objective(adapter: &SeededLowRankAdapter, input: &[f32], upstream: &[f32]) -> f32 {
        let (delta, _) = adapter.forward(input);
        delta.iter().zip(upstream).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn zero_initialized_output_factors_preserve_the_identity_path() {
        let adapter = SeededLowRankAdapter::new(
            9,
            4,
            4,
            SeededAdapterConfig {
                rank: 2,
                seed_count: 3,
            },
        )
        .unwrap();
        let input = [0.2, -0.7, 0.4, 0.9];
        let (delta, features) = adapter.forward(&input);
        assert_eq!(features.len(), 6);
        assert_eq!(delta, vec![0.0; 4]);
        assert!(adapter.output_factors.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn deterministic_initialization_and_branch_count_define_parameter_shapes() {
        let first = SeededLowRankAdapter::new(
            12,
            5,
            5,
            SeededAdapterConfig {
                rank: 3,
                seed_count: 4,
            },
        )
        .unwrap();
        let second = first.clone();
        assert_eq!(first, second);
        assert_eq!(first.input_factors.len(), 4 * 3 * 5);
        assert_eq!(first.output_factors.len(), 4 * 5 * 3);
        assert_eq!(first.parameter_count(), 120);
    }

    #[test]
    fn analytic_factor_gradients_match_centered_finite_differences() {
        let adapter = adapter();
        let input = [0.4, -0.3, 0.8];
        let upstream = [0.6, -0.2, 0.7];
        let (delta, features) = adapter.forward(&input);
        let _ = delta;
        let gradients = adapter.backward(&input, &features, &upstream);
        let epsilon = 1e-3;
        for (index, expected) in gradients.input_factors.iter().enumerate() {
            let mut plus = adapter.clone();
            let mut minus = adapter.clone();
            plus.input_factors[index] += epsilon;
            minus.input_factors[index] -= epsilon;
            let numeric = (objective(&plus, &input, &upstream)
                - objective(&minus, &input, &upstream))
                / (2.0 * epsilon);
            assert!(
                (numeric - expected).abs() < 2e-4,
                "A[{index}]: {numeric} vs {expected}"
            );
        }
        for (index, expected) in gradients.output_factors.iter().enumerate() {
            let mut plus = adapter.clone();
            let mut minus = adapter.clone();
            plus.output_factors[index] += epsilon;
            minus.output_factors[index] -= epsilon;
            let numeric = (objective(&plus, &input, &upstream)
                - objective(&minus, &input, &upstream))
                / (2.0 * epsilon);
            assert!(
                (numeric - expected).abs() < 2e-4,
                "B[{index}]: {numeric} vs {expected}"
            );
        }
        for (index, expected) in gradients.input.iter().enumerate() {
            let mut plus = input;
            let mut minus = input;
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let numeric = (objective(&adapter, &plus, &upstream)
                - objective(&adapter, &minus, &upstream))
                / (2.0 * epsilon);
            assert!(
                (numeric - expected).abs() < 2e-4,
                "x[{index}]: {numeric} vs {expected}"
            );
        }
    }

    #[test]
    fn adapter_configuration_rejects_unsupported_shapes_and_seed_counts() {
        assert!(SeededAdapterConfig {
            rank: 0,
            seed_count: 1
        }
        .validate_for(4)
        .is_err());
        assert!(SeededAdapterConfig {
            rank: 5,
            seed_count: 1
        }
        .validate_for(4)
        .is_err());
        assert!(SeededAdapterConfig {
            rank: 1,
            seed_count: 0
        }
        .validate_for(4)
        .is_err());
        assert!(SeededAdapterConfig {
            rank: 1,
            seed_count: 9
        }
        .validate_for(4)
        .is_err());
    }
}
