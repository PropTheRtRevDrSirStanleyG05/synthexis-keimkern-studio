//! Small clean-room ROSA-inspired 1-bit suffix-automaton residual adapter.
//!
//! The layer follows the documented discrete feature path (sign bits, per-channel suffix
//! automaton, and learned binary embeddings) and the counterfactual bit-flip input-gradient
//! estimator described in the upstream 1-bit experiment. It is deliberately bounded and is
//! not a complete RWKV-8 layer or a canonical implementation of every ROSA variant.

pub(crate) const MAX_ROSA_SEQUENCE_STEPS: usize = 8;
pub(crate) const MAX_ROSA_CHANNELS: usize = 16;
pub(crate) const MIN_ROSA_INPUT_GRADIENT_TAU_MICROS: u32 = 100;
pub(crate) const DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS: u32 = 1_000;
pub(crate) const MAX_ROSA_INPUT_GRADIENT_TAU_MICROS: u32 = 10_000;
const TAU_MICROS_PER_UNIT: f32 = 1_000_000.0;
const EMBEDDING_INIT_MAGNITUDE: f32 = 1.0e-5;
const GRADIENT_CLIP: f32 = 5.0;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RosaInspiredAdapter {
    pub embedding_zero: Vec<f32>,
    pub embedding_one: Vec<f32>,
    /// Source-style scalar floor for the counterfactual input-gradient denominator, in 1e-6s.
    pub input_gradient_tau_micros: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct RosaForwardCache {
    pub(crate) inputs: Vec<Vec<f32>>,
    pub(crate) indices: Vec<Vec<i8>>,
}

#[derive(Debug, Clone)]
pub(crate) struct RosaGradients {
    pub embedding_zero: Vec<f32>,
    pub embedding_one: Vec<f32>,
    pub input: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct SuffixState {
    transitions: [Option<usize>; 2],
    suffix_link: Option<usize>,
    length: usize,
    last_end: Option<usize>,
}

impl SuffixState {
    fn root() -> Self {
        Self {
            transitions: [None, None],
            suffix_link: None,
            length: 0,
            last_end: None,
        }
    }
}

impl RosaInspiredAdapter {
    pub fn new(hidden_dim: usize) -> Result<Self, String> {
        Self::new_with_input_gradient_tau(hidden_dim, DEFAULT_ROSA_INPUT_GRADIENT_TAU_MICROS)
    }

    pub fn new_with_input_gradient_tau(
        hidden_dim: usize,
        input_gradient_tau_micros: u32,
    ) -> Result<Self, String> {
        if !(1..=MAX_ROSA_CHANNELS).contains(&hidden_dim) {
            return Err(format!(
                "The bounded ROSA-inspired adapter supports 1–{MAX_ROSA_CHANNELS} channels."
            ));
        }
        if !(MIN_ROSA_INPUT_GRADIENT_TAU_MICROS..=MAX_ROSA_INPUT_GRADIENT_TAU_MICROS)
            .contains(&input_gradient_tau_micros)
        {
            return Err(format!(
                "The bounded ROSA input-gradient tau must be between {}e-6 and {}e-6.",
                MIN_ROSA_INPUT_GRADIENT_TAU_MICROS, MAX_ROSA_INPUT_GRADIENT_TAU_MICROS
            ));
        }
        Ok(Self {
            embedding_zero: vec![-EMBEDDING_INIT_MAGNITUDE; hidden_dim],
            embedding_one: vec![EMBEDDING_INIT_MAGNITUDE; hidden_dim],
            input_gradient_tau_micros,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.embedding_zero.len() + self.embedding_one.len()
    }

    pub fn validate(&self, hidden_dim: usize) -> Result<(), String> {
        if !(1..=MAX_ROSA_CHANNELS).contains(&hidden_dim)
            || self.embedding_zero.len() != hidden_dim
            || self.embedding_one.len() != hidden_dim
            || self
                .embedding_zero
                .iter()
                .chain(&self.embedding_one)
                .any(|value| !value.is_finite())
            || !(MIN_ROSA_INPUT_GRADIENT_TAU_MICROS..=MAX_ROSA_INPUT_GRADIENT_TAU_MICROS)
                .contains(&self.input_gradient_tau_micros)
        {
            return Err("ROSA-inspired adapter shape or values failed validation.".into());
        }
        Ok(())
    }

    /// Apply the suffix-automaton feature layer and add its learned output as a residual.
    /// Inputs are arranged [time, channel] and are capped at eight steps and sixteen channels.
    pub fn forward(
        &self,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, RosaForwardCache), String> {
        let hidden_dim = self.embedding_zero.len();
        if inputs.is_empty()
            || inputs.len() > MAX_ROSA_SEQUENCE_STEPS
            || self.embedding_one.len() != hidden_dim
            || inputs
                .iter()
                .any(|step| step.len() != hidden_dim || step.iter().any(|value| !value.is_finite()))
        {
            return Err(format!(
                "ROSA-inspired inputs must be finite, non-empty, width {hidden_dim}, and at most {MAX_ROSA_SEQUENCE_STEPS} steps."
            ));
        }

        let mut indices = vec![vec![-1_i8; hidden_dim]; inputs.len()];
        for channel in 0..hidden_dim {
            let bits = inputs
                .iter()
                .map(|step| step[channel] > 0.0)
                .collect::<Vec<_>>();
            let channel_indices = suffix_automaton_indices(&bits);
            for (time, index) in channel_indices.into_iter().enumerate() {
                indices[time][channel] = index;
            }
        }

        let mut outputs = inputs.to_vec();
        for (time, step_indices) in indices.iter().enumerate() {
            for (channel, index) in step_indices.iter().copied().enumerate() {
                let learned = match index {
                    0 => self.embedding_zero[channel],
                    1 => self.embedding_one[channel],
                    _ => 0.0,
                };
                outputs[time][channel] += learned;
            }
        }
        Ok((
            outputs,
            RosaForwardCache {
                inputs: inputs.to_vec(),
                indices,
            },
        ))
    }

    /// Backpropagate through learned embeddings and the documented counterfactual bit-flip
    /// estimator. The direct residual path has its ordinary identity gradient.
    pub fn backward(
        &self,
        cache: &RosaForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> RosaGradients {
        let time_steps = cache.inputs.len();
        let hidden_dim = self.embedding_zero.len();
        assert_eq!(cache.indices.len(), time_steps);
        assert_eq!(output_gradients.len(), time_steps);
        assert!(cache.inputs.iter().all(|step| step.len() == hidden_dim));
        assert!(cache.indices.iter().all(|step| step.len() == hidden_dim));
        assert!(output_gradients.iter().all(|step| step.len() == hidden_dim));

        let mut embedding_zero = vec![0.0; hidden_dim];
        let mut embedding_one = vec![0.0; hidden_dim];
        let mut input = output_gradients.to_vec();

        for channel in 0..hidden_dim {
            let bits = cache
                .inputs
                .iter()
                .map(|step| step[channel] > 0.0)
                .collect::<Vec<_>>();
            let channel_indices = cache
                .indices
                .iter()
                .map(|step| step[channel])
                .collect::<Vec<_>>();
            let upstream = output_gradients
                .iter()
                .map(|step| step[channel])
                .collect::<Vec<_>>();

            let mut base_score = 0.0;
            for (time, index) in channel_indices.iter().copied().enumerate() {
                match index {
                    0 => {
                        embedding_zero[channel] += upstream[time];
                        base_score += upstream[time] * self.embedding_zero[channel];
                    }
                    1 => {
                        embedding_one[channel] += upstream[time];
                        base_score += upstream[time] * self.embedding_one[channel];
                    }
                    _ => {}
                }
            }

            for time in 0..time_steps {
                let counterfactual_score = |flipped_bit: bool| {
                    let mut counterfactual = bits.clone();
                    counterfactual[time] = flipped_bit;
                    let indices = suffix_automaton_indices(&counterfactual);
                    indices
                        .into_iter()
                        .zip(&upstream)
                        .map(|(index, gradient)| match index {
                            0 => gradient * self.embedding_zero[channel],
                            1 => gradient * self.embedding_one[channel],
                            _ => 0.0,
                        })
                        .sum::<f32>()
                };
                let positive_score = if bits[time] {
                    base_score
                } else {
                    counterfactual_score(true)
                };
                let negative_score = if bits[time] {
                    counterfactual_score(false)
                } else {
                    base_score
                };
                let tau = self.input_gradient_tau_micros as f32 / TAU_MICROS_PER_UNIT;
                let magnitude = cache.inputs[time][channel].abs().max(tau);
                input[time][channel] += (positive_score - negative_score) / (2.0 * magnitude);
            }
        }

        RosaGradients {
            embedding_zero,
            embedding_one,
            input,
        }
    }

    pub fn apply_gradients(&mut self, gradients: &RosaGradients, learning_rate: f32) {
        assert_eq!(self.embedding_zero.len(), gradients.embedding_zero.len());
        assert_eq!(self.embedding_one.len(), gradients.embedding_one.len());
        for (parameter, gradient) in self
            .embedding_zero
            .iter_mut()
            .zip(&gradients.embedding_zero)
        {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
        for (parameter, gradient) in self.embedding_one.iter_mut().zip(&gradients.embedding_one) {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
    }
}

/// Return the upstream one-bit ROSA continuation index for each input bit. `-1` means no
/// continuation was found; otherwise the value is the predicted binary continuation symbol.
fn suffix_automaton_indices(bits: &[bool]) -> Vec<i8> {
    if bits.is_empty() {
        return Vec::new();
    }

    let mut states = Vec::with_capacity(2 * bits.len() + 1);
    states.push(SuffixState::root());
    let mut last = 0;
    let mut outputs = vec![-1_i8; bits.len()];

    for (time, bit) in bits.iter().copied().enumerate() {
        let symbol = usize::from(bit);
        let current = states.len();
        states.push(SuffixState {
            transitions: [None, None],
            suffix_link: Some(last),
            length: states[last].length + 1,
            last_end: None,
        });

        let mut state = Some(last);
        while let Some(index) = state {
            if states[index].transitions[symbol].is_some() {
                break;
            }
            states[index].transitions[symbol] = Some(current);
            state = states[index].suffix_link;
        }

        match state {
            None => states[current].suffix_link = Some(0),
            Some(index) => {
                let target = states[index].transitions[symbol]
                    .expect("the matching suffix transition was just found");
                if states[index].length + 1 == states[target].length {
                    states[current].suffix_link = Some(target);
                } else {
                    let clone = states.len();
                    let mut cloned_state = states[target].clone();
                    cloned_state.length = states[index].length + 1;
                    states.push(cloned_state);
                    let mut predecessor = Some(index);
                    while let Some(predecessor_index) = predecessor {
                        if states[predecessor_index].transitions[symbol] != Some(target) {
                            break;
                        }
                        states[predecessor_index].transitions[symbol] = Some(clone);
                        predecessor = states[predecessor_index].suffix_link;
                    }
                    states[target].suffix_link = Some(clone);
                    states[current].suffix_link = Some(clone);
                }
            }
        }

        last = current;
        let mut suffix = Some(last);
        while let Some(index) = suffix {
            if states[index].length > 0 {
                if let Some(end) = states[index].last_end {
                    outputs[time] = i8::from(bits[end + 1]);
                    break;
                }
            }
            suffix = states[index].suffix_link;
        }

        let mut suffix = Some(last);
        while let Some(index) = suffix {
            if states[index].last_end.is_some_and(|end| end >= time) {
                break;
            }
            states[index].last_end = Some(time);
            suffix = states[index].suffix_link;
        }
    }

    outputs
}

#[cfg(test)]
mod tests {
    use super::{
        suffix_automaton_indices, RosaInspiredAdapter, MAX_ROSA_CHANNELS,
        MAX_ROSA_INPUT_GRADIENT_TAU_MICROS, MAX_ROSA_SEQUENCE_STEPS,
        MIN_ROSA_INPUT_GRADIENT_TAU_MICROS,
    };

    fn objective(adapter: &RosaInspiredAdapter, inputs: &[Vec<f32>], upstream: &[Vec<f32>]) -> f32 {
        let (outputs, _) = adapter.forward(inputs).unwrap();
        outputs
            .iter()
            .flatten()
            .zip(upstream.iter().flatten())
            .map(|(output, gradient)| output * gradient)
            .sum()
    }

    #[test]
    fn suffix_automaton_matches_documented_one_bit_traces() {
        let cases = [
            (vec![false], vec![-1]),
            (vec![false, true, false], vec![-1, -1, 1]),
            (vec![false, true, false, true], vec![-1, -1, 1, 0]),
            (vec![true, true, true, true], vec![-1, 1, 1, 1]),
            (vec![true, false, true, true, false], vec![-1, -1, 0, 1, 1]),
            (
                vec![false, false, true, false, false, true],
                vec![-1, 0, -1, 1, 1, 0],
            ),
        ];
        for (bits, expected) in cases {
            assert_eq!(suffix_automaton_indices(&bits), expected);
        }
    }

    #[test]
    fn residual_adapter_is_near_identity_at_initialization_and_trainable() {
        let mut adapter = RosaInspiredAdapter::new(2).unwrap();
        let inputs = vec![vec![0.3, -0.2], vec![-0.1, 0.4], vec![0.8, 0.2]];
        let (outputs, cache) = adapter.forward(&inputs).unwrap();
        assert_eq!(outputs.len(), inputs.len());
        for (output, input) in outputs.iter().flatten().zip(inputs.iter().flatten()) {
            assert!((output - input).abs() <= 1.1e-5);
        }
        let upstream = vec![vec![0.2, -0.1], vec![-0.3, 0.4], vec![0.7, -0.6]];
        let gradients = adapter.backward(&cache, &upstream);
        assert!(gradients
            .embedding_zero
            .iter()
            .chain(&gradients.embedding_one)
            .any(|gradient| *gradient != 0.0));
        assert!(gradients
            .input
            .iter()
            .flatten()
            .all(|value| value.is_finite()));
        let before = adapter.clone();
        adapter.apply_gradients(&gradients, 0.1);
        assert_ne!(adapter, before);
    }

    #[test]
    fn learned_embedding_gradients_match_centered_finite_differences() {
        let mut adapter = RosaInspiredAdapter::new(2).unwrap();
        adapter.embedding_zero = vec![0.2, -0.1];
        adapter.embedding_one = vec![-0.3, 0.4];
        let inputs = vec![vec![0.3, -0.2], vec![-0.1, 0.4], vec![0.8, 0.2]];
        let upstream = vec![vec![0.2, -0.1], vec![-0.3, 0.4], vec![0.7, -0.6]];
        let (_, cache) = adapter.forward(&inputs).unwrap();
        let gradients = adapter.backward(&cache, &upstream);
        let epsilon = 1.0e-3;
        for channel in 0..2 {
            for (embedding, expected) in [
                (0, &gradients.embedding_zero),
                (1, &gradients.embedding_one),
            ] {
                let original = match embedding {
                    0 => adapter.embedding_zero[channel],
                    _ => adapter.embedding_one[channel],
                };
                match embedding {
                    0 => adapter.embedding_zero[channel] = original + epsilon,
                    _ => adapter.embedding_one[channel] = original + epsilon,
                }
                let plus = objective(&adapter, &inputs, &upstream);
                match embedding {
                    0 => adapter.embedding_zero[channel] = original - epsilon,
                    _ => adapter.embedding_one[channel] = original - epsilon,
                }
                let minus = objective(&adapter, &inputs, &upstream);
                match embedding {
                    0 => adapter.embedding_zero[channel] = original,
                    _ => adapter.embedding_one[channel] = original,
                }
                let numeric = (plus - minus) / (2.0 * epsilon);
                assert!((numeric - expected[channel]).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn counterfactual_input_gradient_is_bounded_and_uses_tau_near_zero() {
        let mut adapter = RosaInspiredAdapter::new(1).unwrap();
        adapter.embedding_zero[0] = -0.4;
        adapter.embedding_one[0] = 0.7;
        let inputs = vec![vec![0.0], vec![0.3], vec![-0.2], vec![0.6]];
        let upstream = vec![vec![0.0], vec![0.0], vec![0.0], vec![1.0]];
        let (_, cache) = adapter.forward(&inputs).unwrap();
        let gradients = adapter.backward(&cache, &upstream);
        assert!(gradients
            .input
            .iter()
            .flatten()
            .all(|value| value.is_finite()));
        assert!(gradients.input[0][0].abs() <= 1.0e3);
        assert!(gradients.input[..3]
            .iter()
            .any(|gradient| gradient[0] != 0.0));
    }

    #[test]
    fn configurable_tau_scales_near_zero_counterfactual_gradient_only() {
        let mut low_tau = RosaInspiredAdapter::new_with_input_gradient_tau(1, 100).unwrap();
        let mut high_tau = RosaInspiredAdapter::new_with_input_gradient_tau(1, 1_000).unwrap();
        low_tau.embedding_zero[0] = -0.4;
        low_tau.embedding_one[0] = 0.7;
        high_tau.embedding_zero.clone_from(&low_tau.embedding_zero);
        high_tau.embedding_one.clone_from(&low_tau.embedding_one);
        let inputs = vec![vec![0.0], vec![-0.2], vec![-0.3]];
        let upstream = vec![vec![0.0], vec![1.0], vec![0.0]];
        let (low_outputs, low_cache) = low_tau.forward(&inputs).unwrap();
        let (high_outputs, high_cache) = high_tau.forward(&inputs).unwrap();
        assert_eq!(
            low_outputs, high_outputs,
            "tau must not change the hard forward route"
        );
        let low = low_tau.backward(&low_cache, &upstream).input[0][0];
        let high = high_tau.backward(&high_cache, &upstream).input[0][0];
        assert_ne!(low, 0.0);
        assert!((high - low / 10.0).abs() < 1.0e-4);
        assert!(RosaInspiredAdapter::new_with_input_gradient_tau(
            1,
            MIN_ROSA_INPUT_GRADIENT_TAU_MICROS - 1
        )
        .is_err());
        assert!(RosaInspiredAdapter::new_with_input_gradient_tau(
            1,
            MAX_ROSA_INPUT_GRADIENT_TAU_MICROS + 1
        )
        .is_err());
    }

    #[test]
    fn sequence_and_channel_limits_are_enforced() {
        assert_eq!(MAX_ROSA_CHANNELS, 16);
        assert!(RosaInspiredAdapter::new(MAX_ROSA_CHANNELS + 1).is_err());
        let adapter = RosaInspiredAdapter::new(1).unwrap();
        assert!(adapter
            .forward(&vec![vec![0.0]; MAX_ROSA_SEQUENCE_STEPS + 1])
            .is_err());
        assert!(adapter.forward(&[]).is_err());
    }
}
