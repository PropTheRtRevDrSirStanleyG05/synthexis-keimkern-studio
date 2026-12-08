//! Clean-room bounded CPU Gated DeltaNet-style recurrence and trainable mixer.
//!
//! The per-token state equation is implemented directly. The small mixer adds
//! learned tanh q/k/v projections, sigmoid decay/write gates, optional q/k L2
//! normalization, and manual BPTT. It omits the paper block's short convolution,
//! SiLU feature map, output norm/gate/projection, and chunkwise kernels.

const MAX_GATED_DELTA_DIM: usize = 1024;
const MAX_GATED_DELTA_STATE_CELLS: usize = 1_048_576;
const GATED_DELTA_NORM_EPSILON: f32 = 1.0e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedDeltaConfig {
    pub key_dim: usize,
    pub value_dim: usize,
}

impl GatedDeltaConfig {
    pub fn validate(self) -> Result<(), String> {
        let cells = self
            .key_dim
            .checked_mul(self.value_dim)
            .ok_or_else(|| "Gated DeltaNet state dimensions overflow.".to_string())?;
        if self.key_dim == 0
            || self.value_dim == 0
            || self.key_dim > MAX_GATED_DELTA_DIM
            || self.value_dim > MAX_GATED_DELTA_DIM
            || cells > MAX_GATED_DELTA_STATE_CELLS
        {
            return Err(format!(
                "Gated DeltaNet reference dimensions must be 1–{MAX_GATED_DELTA_DIM}, with at most {MAX_GATED_DELTA_STATE_CELLS} state cells."
            ));
        }
        Ok(())
    }
}

/// Per-head recurrent matrix state, stored row-major as `[value_dim, key_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GatedDeltaState {
    config: GatedDeltaConfig,
    matrix: Vec<f32>,
}

impl GatedDeltaState {
    pub fn zero(config: GatedDeltaConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            matrix: vec![0.0; config.key_dim * config.value_dim],
        })
    }

    /// Construct state from row-major `[value_dim, key_dim]` values.
    pub fn from_matrix(config: GatedDeltaConfig, matrix: Vec<f32>) -> Result<Self, String> {
        config.validate()?;
        if matrix.len() != config.key_dim * config.value_dim
            || matrix.iter().any(|value| !value.is_finite())
        {
            return Err("Gated DeltaNet state has an invalid shape or non-finite value.".into());
        }
        Ok(Self { config, matrix })
    }

    pub fn config(&self) -> GatedDeltaConfig {
        self.config
    }

    pub fn matrix(&self) -> &[f32] {
        &self.matrix
    }

    /// Apply one token's gated delta-rule update and read the result with `query`.
    ///
    /// With row-major state `S` shaped `[value_dim, key_dim]`, the update is
    /// `S' = alpha * S * (I - beta * key * keyᵀ) + beta * value * keyᵀ`,
    /// and the returned vector is `S' * query`. `alpha` and `beta` are already
    /// computed gates in `[0, 1]`; this kernel deliberately does not implement
    /// their learned projections or parameterization. Inputs are used as given;
    /// normalization/projection is the caller's responsibility.
    ///
    /// State is committed only after the complete candidate matrix and output
    /// have been checked for finite values. Invalid inputs or numerical overflow
    /// leave the previous state unchanged.
    pub fn step(
        &mut self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        alpha: f32,
        beta: f32,
    ) -> Result<Vec<f32>, String> {
        if query.len() != self.config.key_dim
            || key.len() != self.config.key_dim
            || value.len() != self.config.value_dim
        {
            return Err("Gated DeltaNet query, key, or value has the wrong dimension.".into());
        }
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err("Gated DeltaNet alpha gate must be finite and in [0, 1].".into());
        }
        if !beta.is_finite() || !(0.0..=1.0).contains(&beta) {
            return Err("Gated DeltaNet beta gate must be finite and in [0, 1].".into());
        }
        if query
            .iter()
            .chain(key)
            .chain(value)
            .any(|element| !element.is_finite())
        {
            return Err("Gated DeltaNet inputs must be finite.".into());
        }

        let mut next_matrix = vec![0.0; self.matrix.len()];
        for (value_index, value_value) in value.iter().enumerate() {
            let row_start = value_index * self.config.key_dim;
            let previous_row = &self.matrix[row_start..row_start + self.config.key_dim];
            let key_projection = previous_row
                .iter()
                .zip(key)
                .map(|(state_value, key_value)| state_value * key_value)
                .sum::<f32>();
            if !key_projection.is_finite() {
                return Err("Gated DeltaNet state update overflowed.".into());
            }

            for key_index in 0..self.config.key_dim {
                let old_value = previous_row[key_index];
                let removal = beta * key_projection * key[key_index];
                let write = beta * value_value * key[key_index];
                let updated = alpha * (old_value - removal) + write;
                if !updated.is_finite() {
                    return Err("Gated DeltaNet state update overflowed.".into());
                }
                next_matrix[row_start + key_index] = updated;
            }
        }

        let mut output = vec![0.0; self.config.value_dim];
        for (value_index, output_value) in output.iter_mut().enumerate() {
            let row_start = value_index * self.config.key_dim;
            *output_value = next_matrix[row_start..row_start + self.config.key_dim]
                .iter()
                .zip(query)
                .map(|(state_value, query_value)| state_value * query_value)
                .sum();
            if !output_value.is_finite() {
                return Err("Gated DeltaNet readout overflowed.".into());
            }
        }

        self.matrix = next_matrix;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::{GatedDeltaConfig, GatedDeltaState};

    #[test]
    fn matches_the_gated_delta_recurrence_for_a_nontrivial_matrix() {
        let config = GatedDeltaConfig {
            key_dim: 2,
            value_dim: 2,
        };
        let mut state = GatedDeltaState::from_matrix(config, vec![2.0, 3.0, 4.0, 5.0]).unwrap();
        let output = state
            .step(&[2.0, -1.0], &[1.0, 1.0], &[8.0, -4.0], 0.5, 0.25)
            .unwrap();

        assert_eq!(state.matrix(), &[2.375, 2.875, -0.125, 0.375]);
        assert_eq!(output, vec![1.875, -0.625]);
    }

    #[test]
    fn zero_beta_applies_decay_then_reads_the_updated_state() {
        let config = GatedDeltaConfig {
            key_dim: 2,
            value_dim: 1,
        };
        let mut state = GatedDeltaState::from_matrix(config, vec![2.0, -4.0]).unwrap();
        let output = state
            .step(&[3.0, 0.5], &[1.0, 1.0], &[100.0], 0.25, 0.0)
            .unwrap();

        assert_eq!(state.matrix(), &[0.5, -1.0]);
        assert_eq!(output, vec![1.0]);
    }

    #[test]
    fn zero_state_writes_a_rank_one_value_key_update() {
        let config = GatedDeltaConfig {
            key_dim: 2,
            value_dim: 2,
        };
        let mut state = GatedDeltaState::zero(config).unwrap();
        let output = state
            .step(&[1.0, 2.0], &[1.0, 0.0], &[2.0, 3.0], 0.8, 0.5)
            .unwrap();

        assert_eq!(state.matrix(), &[1.0, 0.0, 1.5, 0.0]);
        assert_eq!(output, vec![1.0, 1.5]);
    }

    #[test]
    fn invalid_inputs_do_not_mutate_state() {
        let config = GatedDeltaConfig {
            key_dim: 1,
            value_dim: 1,
        };
        let initial = vec![f32::MAX / 2.0];
        let mut state = GatedDeltaState::from_matrix(config, initial.clone()).unwrap();

        assert!(state.step(&[1.0], &[1.0], &[0.0], 1.1, 0.0).is_err());
        assert!(state.step(&[], &[1.0], &[0.0], 1.0, 0.0).is_err());
        assert_eq!(state.matrix(), initial);
    }

    #[test]
    fn overflowing_readout_is_rejected_without_committing_candidate_state() {
        let config = GatedDeltaConfig {
            key_dim: 1,
            value_dim: 1,
        };
        let initial = vec![f32::MAX / 2.0];
        let mut state = GatedDeltaState::from_matrix(config, initial.clone()).unwrap();

        assert!(state.step(&[4.0], &[0.0], &[0.0], 1.0, 0.0).is_err());
        assert_eq!(state.matrix(), initial);
    }

    #[test]
    fn configuration_and_matrix_shapes_are_bounded_and_validated() {
        assert!(GatedDeltaState::zero(GatedDeltaConfig {
            key_dim: 0,
            value_dim: 2,
        })
        .is_err());
        assert!(GatedDeltaState::zero(GatedDeltaConfig {
            key_dim: 1024,
            value_dim: 1025,
        })
        .is_err());
        assert!(GatedDeltaState::from_matrix(
            GatedDeltaConfig {
                key_dim: 2,
                value_dim: 1,
            },
            vec![0.0],
        )
        .is_err());
        assert!(GatedDeltaState::from_matrix(
            GatedDeltaConfig {
                key_dim: 1,
                value_dim: 1,
            },
            vec![f32::NAN],
        )
        .is_err());
    }
}

/// Small trainable single-head Gated DeltaNet-style mixer for the staged CPU trainer.
///
/// This adds learned per-token q/k/v projections and scalar alpha/beta gate projections
/// around [`GatedDeltaState`]. It is a deliberately small clean-room implementation of
/// the documented recurrence, not a reproduction of a complete published model or kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct GatedDeltaMixer {
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    /// Apply paper-style L2 normalization to projected q/k vectors before recurrence/readout.
    /// New mixers enable this; legacy checkpoints without the field load with it disabled.
    pub qk_l2_normalization: bool,
    /// Three row-major projection blocks, in q, k, v order: `[3, hidden, embedding]`.
    pub qkv_projection: Vec<f32>,
    /// Three projection biases, in q, k, v order: `[3, hidden]`.
    pub qkv_bias: Vec<f32>,
    /// Scalar gate projections from the token embedding.
    pub alpha_projection: Vec<f32>,
    pub alpha_bias: f32,
    pub beta_projection: Vec<f32>,
    pub beta_bias: f32,
}

#[derive(Debug, Clone)]
pub struct GatedDeltaForwardCache {
    steps: Vec<GatedDeltaStepCache>,
}

#[derive(Debug, Clone)]
struct GatedDeltaStepCache {
    input: Vec<f32>,
    query_activation: Vec<f32>,
    key_activation: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    alpha: f32,
    beta: f32,
    previous_state: Vec<f32>,
    next_state: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GatedDeltaGradients {
    pub qkv_projection: Vec<f32>,
    pub qkv_bias: Vec<f32>,
    pub alpha_projection: Vec<f32>,
    pub alpha_bias: f32,
    pub beta_projection: Vec<f32>,
    pub beta_bias: f32,
    pub inputs: Vec<Vec<f32>>,
}

impl GatedDeltaMixer {
    pub fn new(seed: u64, embedding_dim: usize, hidden_dim: usize) -> Result<Self, String> {
        let cells = embedding_dim
            .checked_mul(hidden_dim)
            .ok_or_else(|| "Gated DeltaNet projection dimensions overflow.".to_string())?;
        if embedding_dim == 0
            || hidden_dim == 0
            || embedding_dim > MAX_GATED_DELTA_DIM
            || hidden_dim > MAX_GATED_DELTA_DIM
            || cells > MAX_GATED_DELTA_STATE_CELLS / 3
        {
            return Err(format!(
                "Trainable Gated DeltaNet dimensions must be 1–{MAX_GATED_DELTA_DIM}, with at most {} cells per q/k/v projection.",
                MAX_GATED_DELTA_STATE_CELLS / 3
            ));
        }
        let qkv_projection = (0..3 * hidden_dim * embedding_dim)
            .map(|index| gated_delta_init(seed, index, 0x4744_4e51_4b56_5052))
            .collect();
        let qkv_bias = vec![0.0; 3 * hidden_dim];
        let alpha_projection = (0..embedding_dim)
            .map(|index| gated_delta_init(seed, index, 0x4744_4e41_4c50_524f))
            .collect();
        let beta_projection = (0..embedding_dim)
            .map(|index| gated_delta_init(seed, index, 0x4744_4e42_4554_5052))
            .collect();
        let mixer = Self {
            embedding_dim,
            hidden_dim,
            qk_l2_normalization: true,
            qkv_projection,
            qkv_bias,
            alpha_projection,
            alpha_bias: 1.0,
            beta_projection,
            beta_bias: -1.0,
        };
        mixer.validate()?;
        Ok(mixer)
    }

    pub fn parameter_count(&self) -> usize {
        self.qkv_projection.len()
            + self.qkv_bias.len()
            + self.alpha_projection.len()
            + 1
            + self.beta_projection.len()
            + 1
    }

    pub fn validate(&self) -> Result<(), String> {
        let cells = self
            .embedding_dim
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| "Gated DeltaNet projection dimensions overflow.".to_string())?;
        if self.embedding_dim == 0
            || self.hidden_dim == 0
            || self.embedding_dim > MAX_GATED_DELTA_DIM
            || self.hidden_dim > MAX_GATED_DELTA_DIM
            || cells > MAX_GATED_DELTA_STATE_CELLS / 3
            || self.qkv_projection.len() != 3 * cells
            || self.qkv_bias.len() != 3 * self.hidden_dim
            || self.alpha_projection.len() != self.embedding_dim
            || self.beta_projection.len() != self.embedding_dim
            || self
                .qkv_projection
                .iter()
                .chain(&self.qkv_bias)
                .chain(&self.alpha_projection)
                .chain(&self.beta_projection)
                .any(|value| !value.is_finite())
            || !self.alpha_bias.is_finite()
            || !self.beta_bias.is_finite()
        {
            return Err(
                "Trainable Gated DeltaNet parameters failed shape or value validation.".into(),
            );
        }
        Ok(())
    }

    /// Apply the learned projections to an embedding sequence and run the matrix recurrence.
    /// q/k/v use bounded tanh projections; alpha/beta are scalar sigmoid gates.
    pub fn forward(
        &self,
        embeddings: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, GatedDeltaForwardCache), String> {
        self.validate()?;
        if embeddings.iter().any(|input| {
            input.len() != self.embedding_dim || input.iter().any(|value| !value.is_finite())
        }) {
            return Err("Gated DeltaNet embedding sequence has an invalid shape or value.".into());
        }

        let config = GatedDeltaConfig {
            key_dim: self.hidden_dim,
            value_dim: self.hidden_dim,
        };
        let mut state = GatedDeltaState::zero(config)?;
        let mut outputs = Vec::with_capacity(embeddings.len());
        let mut steps = Vec::with_capacity(embeddings.len());
        let projection_block = self.hidden_dim * self.embedding_dim;

        for input in embeddings {
            let mut projected = vec![0.0; 3 * self.hidden_dim];
            for block in 0..3 {
                for row in 0..self.hidden_dim {
                    let offset = block * projection_block + row * self.embedding_dim;
                    let raw = self.qkv_projection[offset..offset + self.embedding_dim]
                        .iter()
                        .zip(input)
                        .map(|(weight, value)| weight * value)
                        .sum::<f32>()
                        + self.qkv_bias[block * self.hidden_dim + row];
                    projected[block * self.hidden_dim + row] = raw.tanh();
                }
            }
            let query_activation = projected[..self.hidden_dim].to_vec();
            let key_activation = projected[self.hidden_dim..2 * self.hidden_dim].to_vec();
            let query = if self.qk_l2_normalization {
                normalize_l2(&query_activation)
            } else {
                query_activation.clone()
            };
            let key = if self.qk_l2_normalization {
                normalize_l2(&key_activation)
            } else {
                key_activation.clone()
            };
            let value = projected[2 * self.hidden_dim..].to_vec();
            let alpha = sigmoid(
                self.alpha_projection
                    .iter()
                    .zip(input)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>()
                    + self.alpha_bias,
            );
            let beta = sigmoid(
                self.beta_projection
                    .iter()
                    .zip(input)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>()
                    + self.beta_bias,
            );
            let previous_state = state.matrix().to_vec();
            let output = state.step(&query, &key, &value, alpha, beta)?;
            steps.push(GatedDeltaStepCache {
                input: input.clone(),
                query_activation,
                key_activation,
                query,
                key,
                value,
                alpha,
                beta,
                previous_state,
                next_state: state.matrix().to_vec(),
            });
            outputs.push(output);
        }
        Ok((outputs, GatedDeltaForwardCache { steps }))
    }

    /// Backpropagate output gradients through the projections and every recurrent state update.
    pub fn backward(
        &self,
        cache: &GatedDeltaForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> Result<GatedDeltaGradients, String> {
        self.validate()?;
        if cache.steps.len() != output_gradients.len()
            || output_gradients.iter().any(|gradient| {
                gradient.len() != self.hidden_dim || gradient.iter().any(|value| !value.is_finite())
            })
        {
            return Err("Gated DeltaNet output gradients have an invalid shape or value.".into());
        }

        let hd = self.hidden_dim;
        let ed = self.embedding_dim;
        let projection_block = hd * ed;
        let mut gradients = GatedDeltaGradients {
            qkv_projection: vec![0.0; self.qkv_projection.len()],
            qkv_bias: vec![0.0; self.qkv_bias.len()],
            alpha_projection: vec![0.0; ed],
            alpha_bias: 0.0,
            beta_projection: vec![0.0; ed],
            beta_bias: 0.0,
            inputs: vec![vec![0.0; ed]; cache.steps.len()],
        };
        let mut next_state_gradient = vec![0.0; hd * hd];

        for time in (0..cache.steps.len()).rev() {
            let step = &cache.steps[time];
            let output_gradient = &output_gradients[time];
            let mut state_gradient = next_state_gradient;
            let mut query_gradient = vec![0.0; hd];
            for (value_index, &output_gradient_value) in output_gradient.iter().enumerate() {
                let row_start = value_index * hd;
                for (key_index, query_gradient_value) in query_gradient.iter_mut().enumerate() {
                    let index = row_start + key_index;
                    state_gradient[index] += output_gradient_value * step.query[key_index];
                    *query_gradient_value += step.next_state[index] * output_gradient_value;
                }
            }
            if self.qk_l2_normalization {
                query_gradient =
                    normalize_l2_backward(&step.query_activation, &step.query, &query_gradient);
            }

            let mut previous_state_gradient = vec![0.0; hd * hd];
            let mut key_gradient = vec![0.0; hd];
            let mut value_gradient = vec![0.0; hd];
            let mut alpha_gradient = 0.0;
            let mut beta_gradient = 0.0;
            for (value_index, value_gradient_value) in value_gradient.iter_mut().enumerate() {
                let row_start = value_index * hd;
                let previous_row = &step.previous_state[row_start..row_start + hd];
                let state_gradient_row = &state_gradient[row_start..row_start + hd];
                let key_projection = previous_row
                    .iter()
                    .zip(&step.key)
                    .map(|(state_value, key_value)| state_value * key_value)
                    .sum::<f32>();
                let gradient_key_projection = state_gradient_row
                    .iter()
                    .zip(&step.key)
                    .map(|(gradient, key_value)| gradient * key_value)
                    .sum::<f32>();
                *value_gradient_value = step.beta * gradient_key_projection;
                for (key_index, key_gradient_value) in key_gradient.iter_mut().enumerate() {
                    let index = row_start + key_index;
                    let old_value = step.previous_state[index];
                    let key_value = step.key[key_index];
                    previous_state_gradient[index] = step.alpha
                        * (state_gradient[index] - step.beta * key_value * gradient_key_projection);
                    *key_gradient_value +=
                        -step.alpha * step.beta * old_value * gradient_key_projection
                            + state_gradient[index]
                                * (step.beta * step.value[value_index]
                                    - step.alpha * step.beta * key_projection);
                    alpha_gradient += state_gradient[index]
                        * (old_value - step.beta * key_projection * key_value);
                    beta_gradient += state_gradient[index]
                        * (-step.alpha * key_projection * key_value
                            + step.value[value_index] * key_value);
                }
            }
            if self.qk_l2_normalization {
                key_gradient =
                    normalize_l2_backward(&step.key_activation, &step.key, &key_gradient);
            }

            for block in 0..3 {
                let activation = match block {
                    0 => &step.query_activation,
                    1 => &step.key_activation,
                    _ => &step.value,
                };
                let activation_gradient = match block {
                    0 => &query_gradient,
                    1 => &key_gradient,
                    _ => &value_gradient,
                };
                for row in 0..hd {
                    let preactivation_gradient =
                        activation_gradient[row] * (1.0 - activation[row] * activation[row]);
                    let parameter_row = block * projection_block + row * ed;
                    gradients.qkv_bias[block * hd + row] += preactivation_gradient;
                    for dimension in 0..ed {
                        gradients.qkv_projection[parameter_row + dimension] +=
                            preactivation_gradient * step.input[dimension];
                        gradients.inputs[time][dimension] +=
                            self.qkv_projection[parameter_row + dimension] * preactivation_gradient;
                    }
                }
            }

            let alpha_pre_gradient = alpha_gradient * step.alpha * (1.0 - step.alpha);
            let beta_pre_gradient = beta_gradient * step.beta * (1.0 - step.beta);
            gradients.alpha_bias += alpha_pre_gradient;
            gradients.beta_bias += beta_pre_gradient;
            for dimension in 0..ed {
                gradients.alpha_projection[dimension] += alpha_pre_gradient * step.input[dimension];
                gradients.beta_projection[dimension] += beta_pre_gradient * step.input[dimension];
                gradients.inputs[time][dimension] += self.alpha_projection[dimension]
                    * alpha_pre_gradient
                    + self.beta_projection[dimension] * beta_pre_gradient;
            }
            next_state_gradient = previous_state_gradient;
        }
        Ok(gradients)
    }

    pub fn apply_gradients(&mut self, gradients: &GatedDeltaGradients, learning_rate: f32) {
        assert_eq!(self.qkv_projection.len(), gradients.qkv_projection.len());
        assert_eq!(self.qkv_bias.len(), gradients.qkv_bias.len());
        assert_eq!(
            self.alpha_projection.len(),
            gradients.alpha_projection.len()
        );
        assert_eq!(self.beta_projection.len(), gradients.beta_projection.len());
        for (parameter, gradient) in self
            .qkv_projection
            .iter_mut()
            .zip(&gradients.qkv_projection)
        {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
        for (parameter, gradient) in self.qkv_bias.iter_mut().zip(&gradients.qkv_bias) {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
        for (parameter, gradient) in self
            .alpha_projection
            .iter_mut()
            .zip(&gradients.alpha_projection)
        {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
        for (parameter, gradient) in self
            .beta_projection
            .iter_mut()
            .zip(&gradients.beta_projection)
        {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
        self.alpha_bias -= learning_rate * gradients.alpha_bias.clamp(-5.0, 5.0);
        self.beta_bias -= learning_rate * gradients.beta_bias.clamp(-5.0, 5.0);
    }
}

fn normalize_l2(vector: &[f32]) -> Vec<f32> {
    let norm =
        (vector.iter().map(|value| value * value).sum::<f32>() + GATED_DELTA_NORM_EPSILON).sqrt();
    vector.iter().map(|value| value / norm).collect()
}

fn normalize_l2_backward(raw: &[f32], normalized: &[f32], gradient: &[f32]) -> Vec<f32> {
    let norm =
        (raw.iter().map(|value| value * value).sum::<f32>() + GATED_DELTA_NORM_EPSILON).sqrt();
    let parallel_gradient = normalized
        .iter()
        .zip(gradient)
        .map(|(value, gradient)| value * gradient)
        .sum::<f32>();
    normalized
        .iter()
        .zip(gradient)
        .map(|(value, gradient)| (gradient - value * parallel_gradient) / norm)
        .collect()
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn gated_delta_init(seed: u64, index: usize, salt: u64) -> f32 {
    ((gated_delta_mix64(seed ^ salt ^ index as u64) % 2001) as f32 / 1000.0 - 1.0) * 0.08
}

fn gated_delta_mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod trainable_tests {
    use super::GatedDeltaMixer;

    fn objective(mixer: &GatedDeltaMixer, inputs: &[Vec<f32>], upstream: &[f32]) -> f32 {
        mixer
            .forward(inputs)
            .unwrap()
            .0
            .last()
            .unwrap()
            .iter()
            .zip(upstream)
            .map(|(value, gradient)| value * gradient)
            .sum()
    }

    #[test]
    fn projected_gated_delta_gradients_match_centered_finite_differences() {
        let mixer = GatedDeltaMixer::new(0x5eed, 2, 2).unwrap();
        let inputs = vec![vec![0.2, -0.4], vec![0.6, 0.3], vec![-0.5, 0.7]];
        let upstream = [0.7, -0.3];
        let output_gradients = vec![vec![0.0; 2], vec![0.0; 2], upstream.to_vec()];
        let (_, cache) = mixer.forward(&inputs).unwrap();
        let gradients = mixer.backward(&cache, &output_gradients).unwrap();
        let epsilon = 1e-3;
        let check = |values: &[f32],
                     expected: &[f32],
                     replace: fn(&mut GatedDeltaMixer) -> &mut Vec<f32>| {
            for (index, analytic) in expected.iter().copied().enumerate() {
                let mut plus = mixer.clone();
                let mut minus = mixer.clone();
                replace(&mut plus)[index] += epsilon;
                replace(&mut minus)[index] -= epsilon;
                let numeric = (objective(&plus, &inputs, &upstream)
                    - objective(&minus, &inputs, &upstream))
                    / (2.0 * epsilon);
                assert!(
                    (numeric - analytic).abs() < 2e-3,
                    "parameter {index}: numeric {numeric}, analytic {analytic}; length {}",
                    values.len()
                );
            }
        };
        check(&mixer.qkv_projection, &gradients.qkv_projection, |m| {
            &mut m.qkv_projection
        });
        check(&mixer.qkv_bias, &gradients.qkv_bias, |m| &mut m.qkv_bias);
        check(&mixer.alpha_projection, &gradients.alpha_projection, |m| {
            &mut m.alpha_projection
        });
        check(&mixer.beta_projection, &gradients.beta_projection, |m| {
            &mut m.beta_projection
        });
        for (parameter, analytic, alpha) in [
            (mixer.alpha_bias, gradients.alpha_bias, true),
            (mixer.beta_bias, gradients.beta_bias, false),
        ] {
            let mut plus = mixer.clone();
            let mut minus = mixer.clone();
            if alpha {
                plus.alpha_bias += epsilon;
                minus.alpha_bias -= epsilon;
            } else {
                plus.beta_bias += epsilon;
                minus.beta_bias -= epsilon;
            }
            let numeric = (objective(&plus, &inputs, &upstream)
                - objective(&minus, &inputs, &upstream))
                / (2.0 * epsilon);
            assert!(
                (numeric - analytic).abs() < 2e-3,
                "bias {parameter}: {numeric} vs {analytic}"
            );
        }
        for time in 0..inputs.len() {
            for dimension in 0..inputs[time].len() {
                let mut plus = inputs.clone();
                let mut minus = inputs.clone();
                plus[time][dimension] += epsilon;
                minus[time][dimension] -= epsilon;
                let numeric = (objective(&mixer, &plus, &upstream)
                    - objective(&mixer, &minus, &upstream))
                    / (2.0 * epsilon);
                assert!(
                    (numeric - gradients.inputs[time][dimension]).abs() < 2e-3,
                    "input [{time}][{dimension}]: {numeric} vs {}",
                    gradients.inputs[time][dimension]
                );
            }
        }
    }

    #[test]
    fn projection_and_gate_parameters_are_deterministic_bounded_and_trainable() {
        let first = GatedDeltaMixer::new(42, 4, 3).unwrap();
        let second = GatedDeltaMixer::new(42, 4, 3).unwrap();
        assert_eq!(first, second);
        assert!(first.qk_l2_normalization);
        first.validate().unwrap();
        assert_eq!(first.parameter_count(), 3 * 3 * 4 + 3 * 3 + 4 + 1 + 4 + 1);
        assert!(GatedDeltaMixer::new(1, 0, 2).is_err());
        assert!(GatedDeltaMixer::new(1, 1024, 1024).is_err());

        let inputs = vec![vec![0.3, -0.7, 0.2, 0.5], vec![-0.2, 0.4, 0.6, -0.1]];
        let (_, cache) = first.forward(&inputs).unwrap();
        let gradients = first
            .backward(&cache, &[vec![0.0; 3], vec![0.4, -0.2, 0.6]])
            .unwrap();
        let mut updated = first.clone();
        updated.apply_gradients(&gradients, 1.0);
        assert_ne!(updated.qkv_projection, first.qkv_projection);
        assert_ne!(updated.alpha_projection, first.alpha_projection);
        assert_ne!(updated.beta_projection, first.beta_projection);
    }

    #[test]
    fn qk_normalization_is_unit_length_stable_at_zero_and_can_be_disabled_for_legacy() {
        let mixer = GatedDeltaMixer::new(0x51a7, 4, 3).unwrap();
        let inputs = vec![vec![3.0, -7.0, 2.0, 5.0]];
        let (_, normalized_cache) = mixer.forward(&inputs).unwrap();
        let step = &normalized_cache.steps[0];
        for vector in [&step.query, &step.key] {
            let norm_squared = vector.iter().map(|value| value * value).sum::<f32>();
            assert!((norm_squared - 1.0).abs() < 1.0e-5);
        }

        let mut legacy = mixer.clone();
        legacy.qk_l2_normalization = false;
        let (_, legacy_cache) = legacy.forward(&inputs).unwrap();
        assert_eq!(
            legacy_cache.steps[0].query,
            legacy_cache.steps[0].query_activation
        );
        assert_eq!(
            legacy_cache.steps[0].key,
            legacy_cache.steps[0].key_activation
        );

        let (zero_output, zero_cache) = mixer.forward(&[vec![0.0; 4]]).unwrap();
        assert_eq!(zero_cache.steps[0].query, vec![0.0; 3]);
        assert_eq!(zero_cache.steps[0].key, vec![0.0; 3]);
        assert!(zero_output[0].iter().all(|value| value.is_finite()));
        assert!(zero_output[0].iter().all(|value| *value == 0.0));
    }
}
