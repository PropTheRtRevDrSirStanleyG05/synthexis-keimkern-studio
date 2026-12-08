//! Clean-room bounded MoSLoRA adapter based on the source equations.
//!
//! For a column hidden vector `h`, the adapter adds `B W A h` to the residual path.
//! The learnable rank-by-rank `W` is input-agnostic and mixes all rank-one A/B
//! subspaces. This is distinct from the project's legacy independently seeded branch adapter.

pub const MAX_RUNNABLE_MOSLORA_RANK: usize = 8;
pub const MAX_RUNNABLE_MOSLORA_ALPHA: usize = 16;
const GRADIENT_CLIP: f32 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MosLoraConfig {
    pub rank: usize,
    pub alpha: usize,
}

impl MosLoraConfig {
    pub fn validate_for(self, input_width: usize) -> Result<(), String> {
        if input_width == 0
            || !(1..=MAX_RUNNABLE_MOSLORA_RANK).contains(&self.rank)
            || self.rank > input_width
            || !(1..=MAX_RUNNABLE_MOSLORA_ALPHA).contains(&self.alpha)
        {
            return Err(format!(
                "The runnable MoSLoRA adapter supports rank 1–{} (no greater than input width) and alpha 1–{}.",
                MAX_RUNNABLE_MOSLORA_RANK, MAX_RUNNABLE_MOSLORA_ALPHA
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MosLoraForwardCache {
    /// `A h`, with A laid out `[rank, input_width]`.
    pub input_projection: Vec<f32>,
    /// `W (A h)`, with W laid out `[rank, rank]` in output-row-major order.
    pub mixed_projection: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MosLoraGradients {
    pub input_factors: Vec<f32>,
    pub mixer: Vec<f32>,
    pub output_factors: Vec<f32>,
    pub input: Vec<f32>,
}

/// A project-level residual insertion of the paper's trainable A-W-B subspace mixer.
///
/// Layouts are `A=[rank,input_width]`, `W=[rank,rank]`, `B=[output_width,rank]`.
/// The stored scalar is the LoRA `alpha`; forward scaling is `alpha/rank`, as in the
/// authors' PEFT implementation. All three matrices are trainable. Initialization is
/// deterministic Kaiming-uniform (PyTorch Linear default bound `1/sqrt(fan_in)`) for
/// A and W, with B initialized to zero as in the paper and author code.
#[derive(Debug, Clone, PartialEq)]
pub struct MosLoraAdapter {
    pub rank: usize,
    pub alpha: usize,
    pub input_width: usize,
    pub output_width: usize,
    /// Seed used only for deterministic initialization; not an optimizer parameter.
    pub initialization_seed: u64,
    pub input_factors: Vec<f32>,
    pub mixer: Vec<f32>,
    pub output_factors: Vec<f32>,
}

impl MosLoraAdapter {
    pub fn new(
        master_seed: u64,
        input_width: usize,
        output_width: usize,
        config: MosLoraConfig,
    ) -> Result<Self, String> {
        config.validate_for(input_width)?;
        if output_width == 0 {
            return Err("The MoSLoRA adapter output width must be nonzero.".into());
        }
        let initialization_seed = mix64(master_seed ^ 0x4d4f_534c_4f52_4101);
        let input_bound = 1.0 / (input_width as f32).sqrt();
        let mixer_bound = 1.0 / (config.rank as f32).sqrt();
        let input_factors = (0..config.rank * input_width)
            .map(|index| {
                kaiming_value(
                    initialization_seed,
                    index,
                    0x4d4f_534c_4f52_4102,
                    input_bound,
                )
            })
            .collect();
        let mixer = (0..config.rank * config.rank)
            .map(|index| {
                kaiming_value(
                    initialization_seed,
                    index,
                    0x4d4f_534c_4f52_4103,
                    mixer_bound,
                )
            })
            .collect();
        let output_factors = vec![0.0; output_width * config.rank];
        Ok(Self {
            rank: config.rank,
            alpha: config.alpha,
            input_width,
            output_width,
            initialization_seed,
            input_factors,
            mixer,
            output_factors,
        })
    }

    pub fn config(&self) -> MosLoraConfig {
        MosLoraConfig {
            rank: self.rank,
            alpha: self.alpha,
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.input_factors.len() + self.mixer.len() + self.output_factors.len()
    }

    pub fn validate(&self, expected_input: usize, expected_output: usize) -> Result<(), String> {
        self.config().validate_for(expected_input)?;
        if self.input_width != expected_input
            || self.output_width != expected_output
            || self.input_factors.len() != self.rank * self.input_width
            || self.mixer.len() != self.rank * self.rank
            || self.output_factors.len() != self.output_width * self.rank
            || self
                .input_factors
                .iter()
                .chain(&self.mixer)
                .chain(&self.output_factors)
                .any(|value| !value.is_finite())
        {
            return Err("MoSLoRA adapter shape or values failed validation.".into());
        }
        Ok(())
    }

    pub fn forward(&self, input: &[f32]) -> (Vec<f32>, MosLoraForwardCache) {
        assert_eq!(input.len(), self.input_width);
        let mut input_projection = vec![0.0; self.rank];
        for (rank_index, projected) in input_projection.iter_mut().enumerate() {
            let start = rank_index * self.input_width;
            *projected = dot(&self.input_factors[start..start + self.input_width], input);
        }
        let mut mixed_projection = vec![0.0; self.rank];
        for (row, mixed) in mixed_projection.iter_mut().enumerate() {
            let start = row * self.rank;
            *mixed = dot(&self.mixer[start..start + self.rank], &input_projection);
        }
        let scale = self.alpha as f32 / self.rank as f32;
        let mut delta = vec![0.0; self.output_width];
        for (output, value) in delta.iter_mut().enumerate() {
            let start = output * self.rank;
            *value = scale
                * dot(
                    &self.output_factors[start..start + self.rank],
                    &mixed_projection,
                );
        }
        (
            delta,
            MosLoraForwardCache {
                input_projection,
                mixed_projection,
            },
        )
    }

    pub fn backward(
        &self,
        input: &[f32],
        cache: &MosLoraForwardCache,
        output_gradient: &[f32],
    ) -> MosLoraGradients {
        assert_eq!(input.len(), self.input_width);
        assert_eq!(cache.input_projection.len(), self.rank);
        assert_eq!(cache.mixed_projection.len(), self.rank);
        assert_eq!(output_gradient.len(), self.output_width);
        let scale = self.alpha as f32 / self.rank as f32;
        let mut input_factors = vec![0.0; self.input_factors.len()];
        let mut mixer = vec![0.0; self.mixer.len()];
        let mut output_factors = vec![0.0; self.output_factors.len()];
        let mut mixed_gradient = vec![0.0; self.rank];
        for (output, &gradient) in output_gradient.iter().enumerate() {
            let start = output * self.rank;
            for (rank_index, mixed_gradient_value) in mixed_gradient.iter_mut().enumerate() {
                let index = start + rank_index;
                output_factors[index] = scale * gradient * cache.mixed_projection[rank_index];
                *mixed_gradient_value += scale * gradient * self.output_factors[index];
            }
        }
        let mut input_projection_gradient = vec![0.0; self.rank];
        for (row, &mixed_gradient_value) in mixed_gradient.iter().enumerate() {
            let start = row * self.rank;
            for column in 0..self.rank {
                mixer[start + column] = mixed_gradient_value * cache.input_projection[column];
                input_projection_gradient[column] +=
                    mixed_gradient_value * self.mixer[start + column];
            }
        }
        let mut input_gradient = vec![0.0; self.input_width];
        for (rank_index, &projection_gradient) in input_projection_gradient.iter().enumerate() {
            let start = rank_index * self.input_width;
            for input_index in 0..self.input_width {
                input_factors[start + input_index] = projection_gradient * input[input_index];
                input_gradient[input_index] +=
                    projection_gradient * self.input_factors[start + input_index];
            }
        }
        MosLoraGradients {
            input_factors,
            mixer,
            output_factors,
            input: input_gradient,
        }
    }

    pub fn apply_gradients(&mut self, gradients: &MosLoraGradients, learning_rate: f32) {
        assert_eq!(self.input_factors.len(), gradients.input_factors.len());
        assert_eq!(self.mixer.len(), gradients.mixer.len());
        assert_eq!(self.output_factors.len(), gradients.output_factors.len());
        for (parameter, gradient) in self.input_factors.iter_mut().zip(&gradients.input_factors) {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
        for (parameter, gradient) in self.mixer.iter_mut().zip(&gradients.mixer) {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
        for (parameter, gradient) in self
            .output_factors
            .iter_mut()
            .zip(&gradients.output_factors)
        {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn kaiming_value(seed: u64, index: usize, salt: u64, bound: f32) -> f32 {
    let sample = (mix64(seed ^ salt ^ index as u64) >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
    (2.0 * sample - 1.0) * bound
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::{MosLoraAdapter, MosLoraConfig};

    fn adapter() -> MosLoraAdapter {
        let mut adapter =
            MosLoraAdapter::new(0x5eed, 3, 2, MosLoraConfig { rank: 2, alpha: 4 }).unwrap();
        adapter
            .output_factors
            .copy_from_slice(&[0.2, -0.4, 0.5, 0.3]);
        adapter
    }

    fn objective(adapter: &MosLoraAdapter, input: &[f32], upstream: &[f32]) -> f32 {
        let (delta, _) = adapter.forward(input);
        delta.iter().zip(upstream).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn zero_initialized_output_projection_preserves_residual_identity() {
        let adapter = MosLoraAdapter::new(9, 4, 4, MosLoraConfig { rank: 2, alpha: 4 }).unwrap();
        let (delta, cache) = adapter.forward(&[0.2, -0.7, 0.4, 0.9]);
        assert_eq!(cache.input_projection.len(), 2);
        assert_eq!(cache.mixed_projection.len(), 2);
        assert_eq!(delta, vec![0.0; 4]);
        assert!(adapter.output_factors.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn deterministic_kaiming_initialization_and_shapes_include_trainable_mixer() {
        let config = MosLoraConfig { rank: 3, alpha: 6 };
        let first = MosLoraAdapter::new(12, 5, 4, config).unwrap();
        let second = MosLoraAdapter::new(12, 5, 4, config).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.input_factors.len(), 3 * 5);
        assert_eq!(first.mixer.len(), 3 * 3);
        assert_eq!(first.output_factors.len(), 4 * 3);
        assert_eq!(first.parameter_count(), 36);
        assert_eq!(first.config(), config);
        assert!(first
            .input_factors
            .iter()
            .all(|value| value.abs() <= 5.0_f32.sqrt().recip()));
        assert!(first
            .mixer
            .iter()
            .all(|value| value.abs() <= 3.0_f32.sqrt().recip()));
    }

    #[test]
    fn analytic_a_w_b_and_input_gradients_match_centered_finite_differences() {
        let adapter = adapter();
        let input = [0.4, -0.3, 0.8];
        let upstream = [0.6, -0.2];
        let (_, cache) = adapter.forward(&input);
        let gradients = adapter.backward(&input, &cache, &upstream);
        let epsilon = 1e-3;
        let check = |name: &str,
                     parameters: &[f32],
                     expected: &[f32],
                     edit: fn(&mut MosLoraAdapter) -> &mut Vec<f32>| {
            for (index, expected) in expected.iter().enumerate() {
                let mut plus = adapter.clone();
                let mut minus = adapter.clone();
                edit(&mut plus)[index] += epsilon;
                edit(&mut minus)[index] -= epsilon;
                let numeric = (objective(&plus, &input, &upstream)
                    - objective(&minus, &input, &upstream))
                    / (2.0 * epsilon);
                assert!(
                    (numeric - expected).abs() < 3e-4,
                    "{name}[{index}]: {numeric} vs {expected} (parameters={})",
                    parameters.len()
                );
            }
        };
        check("A", &adapter.input_factors, &gradients.input_factors, |a| {
            &mut a.input_factors
        });
        check("W", &adapter.mixer, &gradients.mixer, |a| &mut a.mixer);
        check(
            "B",
            &adapter.output_factors,
            &gradients.output_factors,
            |a| &mut a.output_factors,
        );
        for (index, expected) in gradients.input.iter().enumerate() {
            let mut plus = input;
            let mut minus = input;
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let numeric = (objective(&adapter, &plus, &upstream)
                - objective(&adapter, &minus, &upstream))
                / (2.0 * epsilon);
            assert!((numeric - expected).abs() < 3e-4, "x[{index}]");
        }
    }

    #[test]
    fn nonzero_output_factor_gradients_reach_both_a_and_mixer() {
        let adapter = adapter();
        let input = [0.4, -0.3, 0.8];
        let (_, cache) = adapter.forward(&input);
        let gradients = adapter.backward(&input, &cache, &[0.7, -0.2]);
        assert!(gradients
            .input_factors
            .iter()
            .any(|gradient| gradient.abs() > 1e-6));
        assert!(gradients.mixer.iter().any(|gradient| gradient.abs() > 1e-6));
        assert!(gradients
            .output_factors
            .iter()
            .any(|gradient| gradient.abs() > 1e-6));
    }

    #[test]
    fn invalid_rank_alpha_and_shapes_are_rejected() {
        assert!(MosLoraConfig { rank: 0, alpha: 1 }.validate_for(4).is_err());
        assert!(MosLoraConfig { rank: 5, alpha: 1 }.validate_for(4).is_err());
        assert!(MosLoraConfig { rank: 1, alpha: 0 }.validate_for(4).is_err());
        assert!(MosLoraConfig { rank: 1, alpha: 17 }
            .validate_for(4)
            .is_err());
        let mut malformed = adapter();
        malformed.mixer.pop();
        assert!(malformed.validate(3, 2).is_err());
    }
}
