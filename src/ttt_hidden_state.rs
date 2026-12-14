//! A small, clean-room seed-initialized hidden-state recurrence for the procedural model.
//!
//! This is a project-defined TTT-E2E-inspired fast-state layer, not canonical paper TTT-E2E and
//! not a standalone RWKV implementation. Each independent sequence starts from a learned,
//! seed-initialized fast-weight matrix. At each token, a value prediction error drives a rank-one
//! inner update to that matrix; the state is discarded after the sequence. All continuous layer
//! tensors, including the initial state, are trainable by the normal CPU BPTT and procedural TTT
//! paths. Training is sequence-local; shared serving may carry the fast state across input tokens.

use crate::architecture::{
    TttHiddenStateConfig, MAX_TTT_HIDDEN_STATE_RATE_MICROS, MIN_TTT_HIDDEN_STATE_RATE_MICROS,
};

const QKV_SALT: u64 = 0x5454_545f_5156_4b5f;
const DECAY_SALT: u64 = 0x5454_545f_4445_4341;
const UPDATE_SALT: u64 = 0x5454_545f_5550_4454;
const STATE_SALT: u64 = 0x5454_545f_5354_4154;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TttHiddenStateMixer {
    pub(crate) input_dim: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) config: TttHiddenStateConfig,
    /// Meta-learned effective rate; initialized from the GUI-configured rate and kept bounded.
    pub(crate) inner_learning_rate: f32,
    /// Concatenated query, key, and value matrices; each is `[hidden, input]` row-major.
    pub(crate) qkv_projection: Vec<f32>,
    /// Concatenated query, key, and value biases.
    pub(crate) qkv_bias: Vec<f32>,
    /// One input-dependent retention gate per fast-state output row.
    pub(crate) decay_projection: Vec<f32>,
    pub(crate) decay_bias: Vec<f32>,
    /// A scalar token-dependent inner-step gate.
    pub(crate) update_projection: Vec<f32>,
    pub(crate) update_bias: f32,
    /// Learned fast-weight matrix used to initialize each fresh sequence.
    pub(crate) initial_state: Vec<f32>,
}

impl TttHiddenStateMixer {
    pub(crate) fn new(
        seed: u64,
        input_dim: usize,
        hidden_dim: usize,
        config: TttHiddenStateConfig,
    ) -> Self {
        let qkv_len = 3 * hidden_dim * input_dim;
        Self {
            input_dim,
            hidden_dim,
            config,
            inner_learning_rate: config.inner_learning_rate_micros as f32 / 1_000_000.0,
            qkv_projection: (0..qkv_len)
                .map(|index| seeded_weight(seed, index, QKV_SALT, 1.0))
                .collect(),
            qkv_bias: vec![0.0; 3 * hidden_dim],
            decay_projection: (0..hidden_dim * input_dim)
                .map(|index| seeded_weight(seed, index, DECAY_SALT, 1.0))
                .collect(),
            // A mild initial retention preference keeps the seeded state useful across a few steps.
            decay_bias: vec![-1.5; hidden_dim],
            update_projection: (0..input_dim)
                .map(|index| seeded_weight(seed, index, UPDATE_SALT, 1.0))
                .collect(),
            update_bias: 0.0,
            initial_state: (0..hidden_dim * hidden_dim)
                .map(|index| seeded_weight(seed, index, STATE_SALT, 0.25))
                .collect(),
        }
    }

    pub(crate) fn parameter_count(&self) -> usize {
        self.qkv_projection.len()
            + self.qkv_bias.len()
            + self.decay_projection.len()
            + self.decay_bias.len()
            + self.update_projection.len()
            + 1
            + self.initial_state.len()
            + 1
    }

    /// Flat optimizer order shared with `apply_adam_gradients`.
    pub(crate) fn parameter_values(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.parameter_count());
        values.extend_from_slice(&self.qkv_projection);
        values.extend_from_slice(&self.qkv_bias);
        values.extend_from_slice(&self.decay_projection);
        values.extend_from_slice(&self.decay_bias);
        values.extend_from_slice(&self.update_projection);
        values.extend_from_slice(&self.initial_state);
        values.push(self.update_bias);
        values.push(self.inner_learning_rate);
        values
    }

    pub(crate) fn set_parameter_values(&mut self, values: &[f32]) -> Result<(), String> {
        if values.len() != self.parameter_count() {
            return Err(format!(
                "TTT parameter length mismatch: expected {}, got {}",
                self.parameter_count(),
                values.len()
            ));
        }
        let mut source = values.iter().copied();
        self.visit_parameters_mut(&mut |parameter, _| {
            *parameter = source.next().expect("validated TTT parameter count");
        });
        Ok(())
    }

    pub(crate) fn clamp_inner_learning_rate(&mut self) {
        self.inner_learning_rate = self.inner_learning_rate.clamp(
            MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
            MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
        );
    }

    pub(crate) fn visit_parameters_mut(&mut self, visit: &mut impl FnMut(&mut f32, bool)) {
        for values in [
            &mut self.qkv_projection,
            &mut self.qkv_bias,
            &mut self.decay_projection,
            &mut self.decay_bias,
            &mut self.update_projection,
            &mut self.initial_state,
        ] {
            for value in values {
                visit(value, false);
            }
        }
        visit(&mut self.update_bias, false);
        visit(&mut self.inner_learning_rate, true);
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.input_dim == 0
            || self.hidden_dim == 0
            || self.qkv_projection.len() != 3 * self.hidden_dim * self.input_dim
            || self.qkv_bias.len() != 3 * self.hidden_dim
            || self.decay_projection.len() != self.hidden_dim * self.input_dim
            || self.decay_bias.len() != self.hidden_dim
            || self.update_projection.len() != self.input_dim
            || self.initial_state.len() != self.hidden_dim * self.hidden_dim
            || !self.inner_learning_rate.is_finite()
            || !(MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
                ..=MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0)
                .contains(&self.inner_learning_rate)
            || self
                .qkv_projection
                .iter()
                .chain(&self.qkv_bias)
                .chain(&self.decay_projection)
                .chain(&self.decay_bias)
                .chain(&self.update_projection)
                .chain(std::iter::once(&self.update_bias))
                .chain(&self.initial_state)
                .any(|value| !value.is_finite())
        {
            return Err("TTT-E2E Hidden State tensor shapes or values are invalid.".into());
        }
        self.config.validate()
    }

    pub(crate) fn step_in_place(&self, input: &[f32], state: &mut Vec<f32>) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.input_dim);
        let expected_state = self.hidden_dim * self.hidden_dim;
        if state.len() != expected_state {
            *state = self.initial_state.clone();
        }
        let (output, next_state, _) = self.forward_step(input, state);
        *state = next_state;
        output
    }

    pub(crate) fn forward(
        &self,
        inputs: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, TttHiddenStateForwardCache) {
        debug_assert!(inputs.iter().all(|input| input.len() == self.input_dim));
        let mut state = self.initial_state.clone();
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut steps = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (output, next_state, cache) = self.forward_step(input, &state);
            state = next_state;
            outputs.push(output);
            steps.push(cache);
        }
        (outputs, TttHiddenStateForwardCache { steps })
    }

    fn forward_step(
        &self,
        input: &[f32],
        state: &[f32],
    ) -> (Vec<f32>, Vec<f32>, TttHiddenStateStepCache) {
        let width = self.hidden_dim;
        let qkv_block = width * self.input_dim;
        let output_scale = (width as f32).sqrt().recip();
        let mut qkv = vec![0.0; 3 * width];
        for projection in 0..3 {
            for row in 0..width {
                let start = projection * qkv_block + row * self.input_dim;
                qkv[projection * width + row] = self.qkv_bias[projection * width + row]
                    + dot(&self.qkv_projection[start..start + self.input_dim], input);
                qkv[projection * width + row] = qkv[projection * width + row].tanh();
            }
        }
        let query = qkv[..width].to_vec();
        let key = qkv[width..2 * width].to_vec();
        let value = qkv[2 * width..].to_vec();
        let decay = (0..width)
            .map(|row| {
                sigmoid(
                    dot(
                        &self.decay_projection[row * self.input_dim..(row + 1) * self.input_dim],
                        input,
                    ) + self.decay_bias[row],
                )
            })
            .collect::<Vec<_>>();
        let update_gate = sigmoid(dot(&self.update_projection, input) + self.update_bias);
        let eta = self.inner_learning_rate * update_gate;
        let previous_state = state.to_vec();
        let mut next_state = vec![0.0; width * width];
        let mut prediction_error = vec![0.0; width];
        for row in 0..width {
            let row_start = row * width;
            let predicted = dot(&previous_state[row_start..row_start + width], &key);
            prediction_error[row] = value[row] - predicted;
            for column in 0..width {
                let index = row_start + column;
                next_state[index] =
                    decay[row] * previous_state[index] + eta * prediction_error[row] * key[column];
            }
        }
        let output = (0..width)
            .map(|row| {
                (dot(&next_state[row * width..(row + 1) * width], &query) * output_scale).tanh()
            })
            .collect::<Vec<_>>();
        let cache = TttHiddenStateStepCache {
            input: input.to_vec(),
            query,
            key,
            value,
            decay,
            update_gate,
            eta,
            prediction_error,
            previous_state,
            next_state: next_state.clone(),
            output: output.clone(),
        };
        (output, next_state, cache)
    }

    pub(crate) fn backward(
        &self,
        cache: &TttHiddenStateForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> TttHiddenStateGradients {
        debug_assert_eq!(cache.steps.len(), output_gradients.len());
        let width = self.hidden_dim;
        let input_dim = self.input_dim;
        let qkv_block = width * input_dim;
        let output_scale = (width as f32).sqrt().recip();
        let mut gradients = TttHiddenStateGradients::zeros(self);
        let mut input_gradients = vec![vec![0.0; input_dim]; cache.steps.len()];
        let mut next_state_gradient = vec![0.0; width * width];

        for time in (0..cache.steps.len()).rev() {
            let step = &cache.steps[time];
            let mut current_state_gradient = next_state_gradient;
            let mut query_gradient = vec![0.0; width];
            for row in 0..width {
                let preactivation_gradient =
                    output_gradients[time][row] * (1.0 - step.output[row] * step.output[row]);
                let row_start = row * width;
                for column in 0..width {
                    current_state_gradient[row_start + column] +=
                        preactivation_gradient * step.query[column] * output_scale;
                    query_gradient[column] +=
                        preactivation_gradient * step.next_state[row_start + column] * output_scale;
                }
            }

            let mut previous_state_gradient = vec![0.0; width * width];
            let mut key_gradient = vec![0.0; width];
            let mut value_gradient = vec![0.0; width];
            let mut decay_gradient = vec![0.0; width];
            let mut update_gradient = 0.0;
            for row in 0..width {
                let row_start = row * width;
                for column in 0..width {
                    let index = row_start + column;
                    let state_gradient = current_state_gradient[index];
                    decay_gradient[row] += state_gradient * step.previous_state[index];
                    update_gradient +=
                        state_gradient * step.prediction_error[row] * step.key[column];
                    let error_gradient = state_gradient * step.eta * step.key[column];
                    key_gradient[column] += state_gradient * step.eta * step.prediction_error[row];
                    previous_state_gradient[index] += state_gradient * step.decay[row];
                    value_gradient[row] += error_gradient;
                    let predicted_gradient = -error_gradient;
                    previous_state_gradient[index] += predicted_gradient * step.key[column];
                    key_gradient[column] += predicted_gradient * step.previous_state[index];
                }
            }
            let update_pre_gradient = update_gradient
                * self.inner_learning_rate
                * step.update_gate
                * (1.0 - step.update_gate);
            gradients.inner_learning_rate += update_gradient * step.update_gate;
            gradients.update_bias += update_pre_gradient;
            for (dimension, input_value) in step.input.iter().copied().enumerate() {
                gradients.update_projection[dimension] += update_pre_gradient * input_value;
                input_gradients[time][dimension] +=
                    self.update_projection[dimension] * update_pre_gradient;
            }

            let projection_gradients = [query_gradient, key_gradient, value_gradient];
            for projection in 0..3 {
                for row in 0..width {
                    let activation = match projection {
                        0 => step.query[row],
                        1 => step.key[row],
                        _ => step.value[row],
                    };
                    let preactivation_gradient =
                        projection_gradients[projection][row] * (1.0 - activation * activation);
                    gradients.qkv_bias[projection * width + row] += preactivation_gradient;
                    let start = projection * qkv_block + row * input_dim;
                    for (dimension, input_value) in step.input.iter().copied().enumerate() {
                        gradients.qkv_projection[start + dimension] +=
                            preactivation_gradient * input_value;
                        input_gradients[time][dimension] +=
                            self.qkv_projection[start + dimension] * preactivation_gradient;
                    }
                }
            }

            for row in 0..width {
                let decay_pre_gradient =
                    decay_gradient[row] * step.decay[row] * (1.0 - step.decay[row]);
                gradients.decay_bias[row] += decay_pre_gradient;
                for (dimension, input_value) in step.input.iter().copied().enumerate() {
                    let index = row * input_dim + dimension;
                    gradients.decay_projection[index] += decay_pre_gradient * input_value;
                    input_gradients[time][dimension] +=
                        self.decay_projection[index] * decay_pre_gradient;
                }
            }
            next_state_gradient = previous_state_gradient;
        }
        gradients.initial_state = next_state_gradient;
        gradients.inputs = input_gradients;
        gradients
    }

    pub(crate) fn apply_gradients(
        &mut self,
        gradients: &TttHiddenStateGradients,
        learning_rate: f32,
    ) {
        for (parameter, gradient) in self
            .qkv_projection
            .iter_mut()
            .zip(&gradients.qkv_projection)
            .chain(self.qkv_bias.iter_mut().zip(&gradients.qkv_bias))
            .chain(
                self.decay_projection
                    .iter_mut()
                    .zip(&gradients.decay_projection),
            )
            .chain(self.decay_bias.iter_mut().zip(&gradients.decay_bias))
            .chain(
                self.update_projection
                    .iter_mut()
                    .zip(&gradients.update_projection),
            )
            .chain(std::iter::once((
                &mut self.update_bias,
                &gradients.update_bias,
            )))
            .chain(self.initial_state.iter_mut().zip(&gradients.initial_state))
            .chain(std::iter::once((
                &mut self.inner_learning_rate,
                &gradients.inner_learning_rate,
            )))
        {
            *parameter -= learning_rate * gradient.clamp(-5.0, 5.0);
        }
        self.inner_learning_rate = self.inner_learning_rate.clamp(
            MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
            MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
        );
    }

    pub(crate) fn apply_adam_gradients(
        &mut self,
        gradients: &TttHiddenStateGradients,
        adam_m: &mut [f32],
        adam_v: &mut [f32],
        step: usize,
        learning_rate: f32,
    ) {
        debug_assert_eq!(adam_m.len(), self.parameter_count());
        debug_assert_eq!(adam_v.len(), self.parameter_count());
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let mut index = 0;
        for (parameter, gradient) in self
            .qkv_projection
            .iter_mut()
            .zip(&gradients.qkv_projection)
            .chain(self.qkv_bias.iter_mut().zip(&gradients.qkv_bias))
            .chain(
                self.decay_projection
                    .iter_mut()
                    .zip(&gradients.decay_projection),
            )
            .chain(self.decay_bias.iter_mut().zip(&gradients.decay_bias))
            .chain(
                self.update_projection
                    .iter_mut()
                    .zip(&gradients.update_projection),
            )
            .chain(self.initial_state.iter_mut().zip(&gradients.initial_state))
            .chain(std::iter::once((
                &mut self.update_bias,
                &gradients.update_bias,
            )))
            .chain(std::iter::once((
                &mut self.inner_learning_rate,
                &gradients.inner_learning_rate,
            )))
        {
            let g = gradient.clamp(-5.0, 5.0);
            adam_m[index] = b1 * adam_m[index] + (1.0 - b1) * g;
            adam_v[index] = b2 * adam_v[index] + (1.0 - b2) * g * g;
            let mhat = adam_m[index] / bc1;
            let vhat = adam_v[index] / bc2;
            *parameter -= learning_rate * (mhat / (vhat.sqrt() + 1e-8) + 0.005 * *parameter);
            index += 1;
        }
        self.inner_learning_rate = self.inner_learning_rate.clamp(
            MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
            MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0,
        );
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TttHiddenStateForwardCache {
    steps: Vec<TttHiddenStateStepCache>,
}

#[derive(Debug, Clone)]
struct TttHiddenStateStepCache {
    input: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    decay: Vec<f32>,
    update_gate: f32,
    eta: f32,
    prediction_error: Vec<f32>,
    previous_state: Vec<f32>,
    next_state: Vec<f32>,
    output: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct TttHiddenStateGradients {
    pub(crate) qkv_projection: Vec<f32>,
    pub(crate) qkv_bias: Vec<f32>,
    pub(crate) decay_projection: Vec<f32>,
    pub(crate) decay_bias: Vec<f32>,
    pub(crate) update_projection: Vec<f32>,
    pub(crate) update_bias: f32,
    pub(crate) initial_state: Vec<f32>,
    pub(crate) inner_learning_rate: f32,
    pub(crate) inputs: Vec<Vec<f32>>,
}

impl TttHiddenStateGradients {
    fn zeros(mixer: &TttHiddenStateMixer) -> Self {
        Self {
            qkv_projection: vec![0.0; mixer.qkv_projection.len()],
            qkv_bias: vec![0.0; mixer.qkv_bias.len()],
            decay_projection: vec![0.0; mixer.decay_projection.len()],
            decay_bias: vec![0.0; mixer.decay_bias.len()],
            update_projection: vec![0.0; mixer.update_projection.len()],
            update_bias: 0.0,
            initial_state: vec![0.0; mixer.initial_state.len()],
            inner_learning_rate: 0.0,
            inputs: Vec::new(),
        }
    }

    pub(crate) fn accumulate_parameters(&mut self, other: &Self) {
        for (target, source) in self
            .qkv_projection
            .iter_mut()
            .zip(&other.qkv_projection)
            .chain(self.qkv_bias.iter_mut().zip(&other.qkv_bias))
            .chain(
                self.decay_projection
                    .iter_mut()
                    .zip(&other.decay_projection),
            )
            .chain(self.decay_bias.iter_mut().zip(&other.decay_bias))
            .chain(
                self.update_projection
                    .iter_mut()
                    .zip(&other.update_projection),
            )
            .chain(self.initial_state.iter_mut().zip(&other.initial_state))
        {
            *target += *source;
        }
        self.update_bias += other.update_bias;
        self.inner_learning_rate += other.inner_learning_rate;
    }

    pub(crate) fn parameter_values(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(
            self.qkv_projection.len()
                + self.qkv_bias.len()
                + self.decay_projection.len()
                + self.decay_bias.len()
                + self.update_projection.len()
                + self.initial_state.len()
                + 2,
        );
        values.extend_from_slice(&self.qkv_projection);
        values.extend_from_slice(&self.qkv_bias);
        values.extend_from_slice(&self.decay_projection);
        values.extend_from_slice(&self.decay_bias);
        values.extend_from_slice(&self.update_projection);
        values.extend_from_slice(&self.initial_state);
        values.push(self.update_bias);
        values.push(self.inner_learning_rate);
        values
    }

    pub(crate) fn set_parameter_values(&mut self, values: &[f32]) -> Result<(), String> {
        let expected = self.parameter_values().len();
        if values.len() != expected {
            return Err(format!(
                "TTT gradient length mismatch: expected {expected}, got {}",
                values.len()
            ));
        }
        let mut cursor = 0;
        for target in [
            &mut self.qkv_projection,
            &mut self.qkv_bias,
            &mut self.decay_projection,
            &mut self.decay_bias,
            &mut self.update_projection,
            &mut self.initial_state,
        ] {
            let end = cursor + target.len();
            target.copy_from_slice(&values[cursor..end]);
            cursor = end;
        }
        self.update_bias = values[cursor];
        self.inner_learning_rate = values[cursor + 1];
        Ok(())
    }
}

fn seeded_weight(seed: u64, index: usize, salt: u64, scale: f32) -> f32 {
    let mixed = mix64(seed ^ salt ^ index as u64);
    ((mixed % 2001) as f32 / 1000.0 - 1.0) * 0.08 * scale
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn objective(mixer: &TttHiddenStateMixer, inputs: &[Vec<f32>], weights: &[Vec<f32>]) -> f32 {
        mixer
            .forward(inputs)
            .0
            .iter()
            .zip(weights)
            .flat_map(|(output, weight)| output.iter().zip(weight))
            .map(|(output, weight)| output * weight)
            .sum()
    }

    #[test]
    fn packed_ttt_parameter_and_gradient_layout_roundtrips() {
        let config = TttHiddenStateConfig::default();
        let mut mixer = TttHiddenStateMixer::new(31, 3, 4, config);
        let original = mixer.parameter_values();
        let expected_count = mixer.parameter_count();
        assert_eq!(original.len(), expected_count);
        mixer.set_parameter_values(&original).unwrap();
        assert_eq!(mixer.parameter_values(), original);

        let mut gradients = TttHiddenStateGradients::zeros(&mixer);
        let values: Vec<f32> = (0..expected_count)
            .map(|index| index as f32 * 0.01)
            .collect();
        gradients.set_parameter_values(&values).unwrap();
        assert_eq!(gradients.parameter_values(), values);
        assert!(gradients
            .set_parameter_values(&values[..values.len() - 1])
            .is_err());
    }

    #[test]
    fn seeded_initial_fast_state_is_deterministic_trainable_and_sequence_local() {
        let config = TttHiddenStateConfig::default();
        let first = TttHiddenStateMixer::new(42, 2, 3, config);
        let same = TttHiddenStateMixer::new(42, 2, 3, config);
        let other = TttHiddenStateMixer::new(43, 2, 3, config);
        assert_eq!(first, same);
        assert_ne!(first.initial_state, other.initial_state);
        let inputs = vec![vec![0.2, -0.4], vec![-0.1, 0.8]];
        let (outputs, _) = first.forward(&inputs);
        let (repeated, _) = first.forward(&inputs);
        assert_eq!(
            outputs, repeated,
            "each call resets from its learned seed state"
        );
    }

    #[test]
    fn meta_learned_rate_starts_at_each_configured_boundary_and_remains_validated() {
        for rate in [
            MIN_TTT_HIDDEN_STATE_RATE_MICROS,
            MAX_TTT_HIDDEN_STATE_RATE_MICROS,
        ] {
            let config = TttHiddenStateConfig {
                inner_learning_rate_micros: rate,
            };
            let mixer = TttHiddenStateMixer::new(7, 2, 2, config);
            assert_eq!(mixer.inner_learning_rate, rate as f32 / 1_000_000.0);
            assert!(mixer.validate().is_ok());
        }
        let mut invalid = TttHiddenStateMixer::new(7, 2, 2, TttHiddenStateConfig::default());
        invalid.inner_learning_rate = 0.5;
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn manual_bptt_matches_finite_differences_for_state_projection_and_input() {
        let mut mixer = TttHiddenStateMixer::new(0xabc, 2, 2, TttHiddenStateConfig::default());
        mixer
            .initial_state
            .copy_from_slice(&[0.11, -0.07, 0.04, 0.09]);
        mixer.qkv_projection[0] = 0.23;
        mixer.decay_projection[1] = -0.17;
        mixer.update_projection[0] = 0.21;
        let inputs = vec![vec![0.3, -0.4], vec![-0.2, 0.7], vec![0.6, 0.1]];
        let output_weights = vec![vec![0.2, -0.5], vec![-0.3, 0.4], vec![0.7, 0.1]];
        let (_, cache) = mixer.forward(&inputs);
        let gradients = mixer.backward(&cache, &output_weights);
        let epsilon = 1.0e-3;

        macro_rules! check_parameter {
            ($field:ident, $index:expr, $analytic:expr, $label:expr) => {{
                let original = mixer.$field[$index];
                mixer.$field[$index] = original + epsilon;
                let plus = objective(&mixer, &inputs, &output_weights);
                mixer.$field[$index] = original - epsilon;
                let minus = objective(&mixer, &inputs, &output_weights);
                mixer.$field[$index] = original;
                let numeric = (plus - minus) / (2.0 * epsilon);
                assert!(
                    ($analytic - numeric).abs() < 2.0e-4,
                    "{}: analytic {}, numeric {numeric}",
                    $label,
                    $analytic
                );
            }};
        }
        check_parameter!(
            initial_state,
            0,
            gradients.initial_state[0],
            "initial fast state"
        );
        check_parameter!(
            qkv_projection,
            0,
            gradients.qkv_projection[0],
            "query/key/value projection"
        );
        check_parameter!(
            decay_projection,
            1,
            gradients.decay_projection[1],
            "decay projection"
        );
        check_parameter!(
            update_projection,
            0,
            gradients.update_projection[0],
            "inner-step projection"
        );
        let original_rate = mixer.inner_learning_rate;
        mixer.inner_learning_rate = original_rate + epsilon;
        let plus = objective(&mixer, &inputs, &output_weights);
        mixer.inner_learning_rate = original_rate - epsilon;
        let minus = objective(&mixer, &inputs, &output_weights);
        mixer.inner_learning_rate = original_rate;
        let numeric_rate = (plus - minus) / (2.0 * epsilon);
        assert!(
            (gradients.inner_learning_rate - numeric_rate).abs() < 2.0e-4,
            "meta-learned inner rate: analytic {}, numeric {numeric_rate}",
            gradients.inner_learning_rate
        );

        let mut plus_inputs = inputs.clone();
        let mut minus_inputs = inputs.clone();
        plus_inputs[1][0] += epsilon;
        minus_inputs[1][0] -= epsilon;
        let numeric_input = (objective(&mixer, &plus_inputs, &output_weights)
            - objective(&mixer, &minus_inputs, &output_weights))
            / (2.0 * epsilon);
        assert!((gradients.inputs[1][0] - numeric_input).abs() < 2.0e-4);
    }
}
