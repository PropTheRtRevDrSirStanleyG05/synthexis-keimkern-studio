//! Project-defined bounded matrix-valued recurrence for the Chimera stack.
//!
//! This clean-room layer is inspired at a high level by selective and matrix-state ideas in
//! Mamba 1/2/3, but is not a Mamba model, uses no pretrained weights, and does not claim exact
//! equation or implementation parity with those projects. Each sequence starts from a learned
//! square fast-state matrix. Input-conditioned row/column retention and a gated rank-one write
//! update that matrix; an input-conditioned query reads the updated state for the layer output.

const MAX_WIDTH: usize = 16;
const MAX_PARAMETERS: usize = 16_384;
const GRADIENT_CLIP: f32 = 5.0;

#[derive(Debug, Clone, PartialEq)]
pub struct StateMatrixMixer {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub state_dim: usize,
    pub key_projection: Vec<f32>,
    pub key_bias: Vec<f32>,
    pub value_projection: Vec<f32>,
    pub value_bias: Vec<f32>,
    pub query_projection: Vec<f32>,
    pub query_bias: Vec<f32>,
    pub row_retention_projection: Vec<f32>,
    pub row_retention_bias: Vec<f32>,
    pub column_retention_projection: Vec<f32>,
    pub column_retention_bias: Vec<f32>,
    pub write_projection: Vec<f32>,
    pub write_bias: f32,
    pub initial_state: Vec<f32>,
    pub readout_projection: Vec<f32>,
    pub skip_projection: Vec<f32>,
    pub output_bias: Vec<f32>,
}

impl StateMatrixMixer {
    pub fn new(seed: u64, input_dim: usize, hidden_dim: usize) -> Result<Self, String> {
        if !(1..=MAX_WIDTH).contains(&input_dim) || !(1..=MAX_WIDTH).contains(&hidden_dim) {
            return Err(format!("State Matrix dimensions must be 1–{MAX_WIDTH}."));
        }
        let state_dim = hidden_dim;
        let matrix_len = state_dim * input_dim;
        let init =
            |index: usize, salt: u64, scale: f32| (unit(seed, index, salt) * 2.0 - 1.0) * scale;
        let mixer = Self {
            input_dim,
            hidden_dim,
            state_dim,
            key_projection: (0..matrix_len)
                .map(|i| init(i, 0x534d_4b45_595f_5052, 0.5 / (input_dim as f32).sqrt()))
                .collect(),
            key_bias: vec![0.0; state_dim],
            value_projection: (0..matrix_len)
                .map(|i| init(i, 0x534d_5641_4c5f_5052, 0.5 / (input_dim as f32).sqrt()))
                .collect(),
            value_bias: vec![0.0; state_dim],
            query_projection: (0..matrix_len)
                .map(|i| init(i, 0x534d_5155_455f_5052, 0.5 / (input_dim as f32).sqrt()))
                .collect(),
            query_bias: vec![0.0; state_dim],
            row_retention_projection: (0..matrix_len)
                .map(|i| init(i, 0x534d_524f_575f_5052, 0.25 / (input_dim as f32).sqrt()))
                .collect(),
            row_retention_bias: vec![1.5; state_dim],
            column_retention_projection: (0..matrix_len)
                .map(|i| init(i, 0x534d_434f_4c5f_5052, 0.25 / (input_dim as f32).sqrt()))
                .collect(),
            column_retention_bias: vec![1.5; state_dim],
            write_projection: (0..input_dim)
                .map(|i| init(i, 0x534d_5752_4954_455f, 0.25 / (input_dim as f32).sqrt()))
                .collect(),
            write_bias: -1.0,
            initial_state: (0..state_dim * state_dim)
                .map(|i| init(i, 0x534d_494e_4954_5354, 0.02))
                .collect(),
            readout_projection: (0..hidden_dim * state_dim)
                .map(|i| init(i, 0x534d_5245_4144_4f55, 0.5 / (state_dim as f32).sqrt()))
                .collect(),
            skip_projection: (0..hidden_dim * input_dim)
                .map(|i| init(i, 0x534d_534b_4950_5052, 0.25 / (input_dim as f32).sqrt()))
                .collect(),
            output_bias: vec![0.0; hidden_dim],
        };
        mixer.validate()?;
        Ok(mixer)
    }

    pub fn parameter_count(&self) -> usize {
        self.key_projection.len()
            + self.key_bias.len()
            + self.value_projection.len()
            + self.value_bias.len()
            + self.query_projection.len()
            + self.query_bias.len()
            + self.row_retention_projection.len()
            + self.row_retention_bias.len()
            + self.column_retention_projection.len()
            + self.column_retention_bias.len()
            + self.write_projection.len()
            + 1
            + self.initial_state.len()
            + self.readout_projection.len()
            + self.skip_projection.len()
            + self.output_bias.len()
    }

    pub fn validate(&self) -> Result<(), String> {
        let input = self.input_dim;
        let width = self.state_dim;
        let hidden = self.hidden_dim;
        let expected = [
            (self.key_projection.len(), width.saturating_mul(input)),
            (self.key_bias.len(), width),
            (self.value_projection.len(), width.saturating_mul(input)),
            (self.value_bias.len(), width),
            (self.query_projection.len(), width.saturating_mul(input)),
            (self.query_bias.len(), width),
            (
                self.row_retention_projection.len(),
                width.saturating_mul(input),
            ),
            (self.row_retention_bias.len(), width),
            (
                self.column_retention_projection.len(),
                width.saturating_mul(input),
            ),
            (self.column_retention_bias.len(), width),
            (self.write_projection.len(), input),
            (self.initial_state.len(), width.saturating_mul(width)),
            (self.readout_projection.len(), hidden.saturating_mul(width)),
            (self.skip_projection.len(), hidden.saturating_mul(input)),
            (self.output_bias.len(), hidden),
        ];
        let all_values = self
            .key_projection
            .iter()
            .chain(&self.key_bias)
            .chain(&self.value_projection)
            .chain(&self.value_bias)
            .chain(&self.query_projection)
            .chain(&self.query_bias)
            .chain(&self.row_retention_projection)
            .chain(&self.row_retention_bias)
            .chain(&self.column_retention_projection)
            .chain(&self.column_retention_bias)
            .chain(&self.write_projection)
            .chain(std::iter::once(&self.write_bias))
            .chain(&self.initial_state)
            .chain(&self.readout_projection)
            .chain(&self.skip_projection)
            .chain(&self.output_bias);
        if !(1..=MAX_WIDTH).contains(&input)
            || !(1..=MAX_WIDTH).contains(&hidden)
            || self.state_dim != hidden
            || expected.iter().any(|(actual, wanted)| actual != wanted)
            || self.parameter_count() > MAX_PARAMETERS
            || all_values.into_iter().any(|value| !value.is_finite())
        {
            return Err("State Matrix parameter shapes or values failed validation.".into());
        }
        Ok(())
    }

    pub fn forward(
        &self,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, StateMatrixForwardCache), String> {
        self.validate()?;
        if inputs
            .iter()
            .any(|input| input.len() != self.input_dim || input.iter().any(|v| !v.is_finite()))
        {
            return Err(
                "State Matrix input sequence has an invalid shape or non-finite value.".into(),
            );
        }
        let d = self.state_dim;
        let mut state = self.initial_state.clone();
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut steps = Vec::with_capacity(inputs.len());
        for input in inputs {
            let key_pre = project(
                &self.key_projection,
                &self.key_bias,
                d,
                self.input_dim,
                input,
            );
            let value_pre = project(
                &self.value_projection,
                &self.value_bias,
                d,
                self.input_dim,
                input,
            );
            let query_pre = project(
                &self.query_projection,
                &self.query_bias,
                d,
                self.input_dim,
                input,
            );
            let row_pre = project(
                &self.row_retention_projection,
                &self.row_retention_bias,
                d,
                self.input_dim,
                input,
            );
            let column_pre = project(
                &self.column_retention_projection,
                &self.column_retention_bias,
                d,
                self.input_dim,
                input,
            );
            let key = key_pre.iter().map(|x| x.tanh()).collect::<Vec<_>>();
            let value = value_pre.iter().map(|x| x.tanh()).collect::<Vec<_>>();
            let query = query_pre.iter().map(|x| x.tanh()).collect::<Vec<_>>();
            let row_retention = row_pre.iter().map(|x| sigmoid(*x)).collect::<Vec<_>>();
            let column_retention = column_pre.iter().map(|x| sigmoid(*x)).collect::<Vec<_>>();
            let write_pre = dot(&self.write_projection, input) + self.write_bias;
            let write_gate = sigmoid(write_pre);
            let previous_state = state;
            let mut next_state = vec![0.0; d * d];
            for row in 0..d {
                for column in 0..d {
                    let index = row * d + column;
                    next_state[index] =
                        row_retention[row] * column_retention[column] * previous_state[index]
                            + write_gate * value[row] * key[column];
                }
            }
            let mut read = vec![0.0; d];
            for row in 0..d {
                for column in 0..d {
                    read[row] += next_state[row * d + column] * query[column];
                }
            }
            let mut output_pre = self.output_bias.clone();
            for row in 0..self.hidden_dim {
                for column in 0..d {
                    output_pre[row] += self.readout_projection[row * d + column] * read[column];
                }
                for column in 0..self.input_dim {
                    output_pre[row] +=
                        self.skip_projection[row * self.input_dim + column] * input[column];
                }
            }
            let output = output_pre.iter().map(|x| x.tanh()).collect::<Vec<_>>();
            if next_state.iter().chain(&output).any(|x| !x.is_finite()) {
                return Err("State Matrix recurrence produced a non-finite value.".into());
            }
            state = next_state.clone();
            outputs.push(output.clone());
            steps.push(StateMatrixStepCache {
                input: input.clone(),
                key,
                value,
                query,
                row_retention,
                column_retention,
                write_gate,
                previous_state,
                next_state,
                read,
                output,
            });
        }
        Ok((outputs, StateMatrixForwardCache { steps }))
    }

    pub fn backward(
        &self,
        cache: &StateMatrixForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> Result<StateMatrixGradients, String> {
        self.validate()?;
        let d = self.state_dim;
        if cache.steps.len() != output_gradients.len()
            || output_gradients
                .iter()
                .any(|g| g.len() != self.hidden_dim || g.iter().any(|v| !v.is_finite()))
        {
            return Err("State Matrix output gradients have an invalid shape or value.".into());
        }
        let mut gradients = StateMatrixGradients::zero_like(self, cache.steps.len());
        let mut next_state_gradient = vec![0.0; d * d];
        for time in (0..cache.steps.len()).rev() {
            let step = &cache.steps[time];
            let mut read_gradient = vec![0.0; d];
            let mut input_gradient = vec![0.0; self.input_dim];
            let mut output_pre_gradient = vec![0.0; self.hidden_dim];
            for row in 0..self.hidden_dim {
                let grad =
                    output_gradients[time][row] * (1.0 - step.output[row] * step.output[row]);
                output_pre_gradient[row] = grad;
                gradients.output_bias[row] += grad;
                for column in 0..d {
                    let index = row * d + column;
                    gradients.readout_projection[index] += grad * step.read[column];
                    read_gradient[column] += self.readout_projection[index] * grad;
                }
                for column in 0..self.input_dim {
                    let index = row * self.input_dim + column;
                    gradients.skip_projection[index] += grad * step.input[column];
                    input_gradient[column] += self.skip_projection[index] * grad;
                }
            }
            let mut state_gradient = next_state_gradient;
            let mut query_gradient = vec![0.0; d];
            for row in 0..d {
                for column in 0..d {
                    let index = row * d + column;
                    state_gradient[index] += read_gradient[row] * step.query[column];
                    query_gradient[column] += read_gradient[row] * step.next_state[index];
                }
            }
            let mut previous_state_gradient = vec![0.0; d * d];
            let mut key_gradient = vec![0.0; d];
            let mut value_gradient = vec![0.0; d];
            let mut row_gradient = vec![0.0; d];
            let mut column_gradient = vec![0.0; d];
            let mut write_gradient = 0.0;
            for row in 0..d {
                for column in 0..d {
                    let index = row * d + column;
                    let grad = state_gradient[index];
                    let retention = step.row_retention[row] * step.column_retention[column];
                    previous_state_gradient[index] = grad * retention;
                    row_gradient[row] +=
                        grad * step.column_retention[column] * step.previous_state[index];
                    column_gradient[column] +=
                        grad * step.row_retention[row] * step.previous_state[index];
                    write_gradient += grad * step.value[row] * step.key[column];
                    value_gradient[row] += grad * step.write_gate * step.key[column];
                    key_gradient[column] += grad * step.write_gate * step.value[row];
                }
            }
            accumulate_projection(
                &self.query_projection,
                &step.input,
                &query_gradient,
                &step.query,
                true,
                &mut gradients.query_projection,
                &mut gradients.query_bias,
                &mut input_gradient,
            );
            accumulate_projection(
                &self.key_projection,
                &step.input,
                &key_gradient,
                &step.key,
                true,
                &mut gradients.key_projection,
                &mut gradients.key_bias,
                &mut input_gradient,
            );
            accumulate_projection(
                &self.value_projection,
                &step.input,
                &value_gradient,
                &step.value,
                true,
                &mut gradients.value_projection,
                &mut gradients.value_bias,
                &mut input_gradient,
            );
            let row_pre_gradient = row_gradient
                .iter()
                .enumerate()
                .map(|(i, g)| g * step.row_retention[i] * (1.0 - step.row_retention[i]))
                .collect::<Vec<_>>();
            accumulate_linear(
                &self.row_retention_projection,
                &step.input,
                &row_pre_gradient,
                d,
                self.input_dim,
                &mut gradients.row_retention_projection,
                &mut gradients.row_retention_bias,
                &mut input_gradient,
            );
            let col_pre_gradient = column_gradient
                .iter()
                .enumerate()
                .map(|(i, g)| g * step.column_retention[i] * (1.0 - step.column_retention[i]))
                .collect::<Vec<_>>();
            accumulate_linear(
                &self.column_retention_projection,
                &step.input,
                &col_pre_gradient,
                d,
                self.input_dim,
                &mut gradients.column_retention_projection,
                &mut gradients.column_retention_bias,
                &mut input_gradient,
            );
            let write_pre_gradient = write_gradient * step.write_gate * (1.0 - step.write_gate);
            gradients.write_bias += write_pre_gradient;
            for column in 0..self.input_dim {
                gradients.write_projection[column] += write_pre_gradient * step.input[column];
                input_gradient[column] += self.write_projection[column] * write_pre_gradient;
            }
            gradients.inputs[time] = input_gradient;
            next_state_gradient = previous_state_gradient;
        }
        gradients.initial_state = next_state_gradient;
        Ok(gradients)
    }

    pub fn apply_gradients(&mut self, gradients: &StateMatrixGradients, learning_rate: f32) {
        macro_rules! update {
            ($field:ident) => {
                for (parameter, gradient) in self.$field.iter_mut().zip(&gradients.$field) {
                    *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
                }
            };
        }
        update!(key_projection);
        update!(key_bias);
        update!(value_projection);
        update!(value_bias);
        update!(query_projection);
        update!(query_bias);
        update!(row_retention_projection);
        update!(row_retention_bias);
        update!(column_retention_projection);
        update!(column_retention_bias);
        update!(write_projection);
        update!(initial_state);
        update!(readout_projection);
        update!(skip_projection);
        update!(output_bias);
        self.write_bias -=
            learning_rate * gradients.write_bias.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
    }
}

fn project(weights: &[f32], bias: &[f32], rows: usize, columns: usize, input: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|row| bias[row] + dot(&weights[row * columns..(row + 1) * columns], input))
        .collect()
}
fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}
fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}
fn accumulate_linear(
    weights: &[f32],
    input: &[f32],
    pre_gradient: &[f32],
    rows: usize,
    columns: usize,
    weight_gradient: &mut [f32],
    bias_gradient: &mut [f32],
    input_gradient: &mut [f32],
) {
    for row in 0..rows {
        bias_gradient[row] += pre_gradient[row];
        for column in 0..columns {
            let index = row * columns + column;
            weight_gradient[index] += pre_gradient[row] * input[column];
            input_gradient[column] += weights[index] * pre_gradient[row];
        }
    }
}
fn accumulate_projection(
    weights: &[f32],
    input: &[f32],
    activation_gradient: &[f32],
    activated: &[f32],
    tanh_activation: bool,
    weight_gradient: &mut [f32],
    bias_gradient: &mut [f32],
    input_gradient: &mut [f32],
) {
    let pre_gradient = activation_gradient
        .iter()
        .enumerate()
        .map(|(i, g)| {
            if tanh_activation {
                g * (1.0 - activated[i] * activated[i])
            } else {
                *g
            }
        })
        .collect::<Vec<_>>();
    accumulate_linear(
        weights,
        input,
        &pre_gradient,
        activated.len(),
        input.len(),
        weight_gradient,
        bias_gradient,
        input_gradient,
    );
}
fn unit(seed: u64, index: usize, salt: u64) -> f32 {
    (mix64(seed ^ salt ^ index as u64) >> 40) as f32 / ((1_u32 << 24) - 1) as f32
}
fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[derive(Debug, Clone)]
pub struct StateMatrixForwardCache {
    steps: Vec<StateMatrixStepCache>,
}
#[derive(Debug, Clone)]
struct StateMatrixStepCache {
    input: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    query: Vec<f32>,
    row_retention: Vec<f32>,
    column_retention: Vec<f32>,
    write_gate: f32,
    previous_state: Vec<f32>,
    next_state: Vec<f32>,
    read: Vec<f32>,
    output: Vec<f32>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct StateMatrixGradients {
    pub key_projection: Vec<f32>,
    pub key_bias: Vec<f32>,
    pub value_projection: Vec<f32>,
    pub value_bias: Vec<f32>,
    pub query_projection: Vec<f32>,
    pub query_bias: Vec<f32>,
    pub row_retention_projection: Vec<f32>,
    pub row_retention_bias: Vec<f32>,
    pub column_retention_projection: Vec<f32>,
    pub column_retention_bias: Vec<f32>,
    pub write_projection: Vec<f32>,
    pub write_bias: f32,
    pub initial_state: Vec<f32>,
    pub readout_projection: Vec<f32>,
    pub skip_projection: Vec<f32>,
    pub output_bias: Vec<f32>,
    pub inputs: Vec<Vec<f32>>,
}
impl StateMatrixGradients {
    fn zero_like(mixer: &StateMatrixMixer, steps: usize) -> Self {
        Self {
            key_projection: vec![0.0; mixer.key_projection.len()],
            key_bias: vec![0.0; mixer.key_bias.len()],
            value_projection: vec![0.0; mixer.value_projection.len()],
            value_bias: vec![0.0; mixer.value_bias.len()],
            query_projection: vec![0.0; mixer.query_projection.len()],
            query_bias: vec![0.0; mixer.query_bias.len()],
            row_retention_projection: vec![0.0; mixer.row_retention_projection.len()],
            row_retention_bias: vec![0.0; mixer.row_retention_bias.len()],
            column_retention_projection: vec![0.0; mixer.column_retention_projection.len()],
            column_retention_bias: vec![0.0; mixer.column_retention_bias.len()],
            write_projection: vec![0.0; mixer.write_projection.len()],
            write_bias: 0.0,
            initial_state: vec![0.0; mixer.initial_state.len()],
            readout_projection: vec![0.0; mixer.readout_projection.len()],
            skip_projection: vec![0.0; mixer.skip_projection.len()],
            output_bias: vec![0.0; mixer.output_bias.len()],
            inputs: vec![vec![0.0; mixer.input_dim]; steps],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StateMatrixMixer;
    fn objective(mixer: &StateMatrixMixer, inputs: &[Vec<f32>], upstream: &[Vec<f32>]) -> f32 {
        mixer
            .forward(inputs)
            .unwrap()
            .0
            .iter()
            .zip(upstream)
            .flat_map(|(y, g)| y.iter().zip(g))
            .map(|(y, g)| y * g)
            .sum()
    }

    #[test]
    fn independent_sequences_reset_to_the_learned_matrix_state() {
        let mut mixer = StateMatrixMixer::new(7, 1, 1).unwrap();
        mixer.key_projection[0] = 1.0;
        mixer.value_projection[0] = 1.0;
        mixer.query_projection[0] = 1.0;
        mixer.row_retention_projection[0] = 0.0;
        mixer.row_retention_bias[0] = 0.0;
        mixer.column_retention_projection[0] = 0.0;
        mixer.column_retention_bias[0] = 0.0;
        mixer.write_projection[0] = 0.0;
        mixer.write_bias = 0.0;
        mixer.initial_state[0] = 0.0;
        mixer.readout_projection[0] = 1.0;
        mixer.skip_projection[0] = 0.0;
        mixer.output_bias[0] = 0.0;

        let inputs = [vec![1.0], vec![1.0]];
        let combined = mixer.forward(&inputs).unwrap().0;
        let independent = mixer.forward(&inputs[1..]).unwrap().0;
        let repeated_independent = mixer.forward(&inputs[1..]).unwrap().0;

        assert_eq!(independent, repeated_independent);
        assert_ne!(combined[1], independent[0]);
    }

    #[test]
    fn deterministic_bounded_matrix_state_and_manual_bptt_match_finite_differences() {
        let mixer = StateMatrixMixer::new(0x5eed, 2, 3).unwrap();
        assert_eq!(mixer, StateMatrixMixer::new(0x5eed, 2, 3).unwrap());
        assert_eq!(mixer.initial_state.len(), 9);
        assert!(StateMatrixMixer::new(1, 17, 2).is_err());
        let inputs = vec![vec![0.2, -0.4], vec![0.6, 0.3], vec![-0.5, 0.7]];
        let upstream = vec![
            vec![0.3, -0.2, 0.1],
            vec![-0.1, 0.4, -0.2],
            vec![0.7, -0.3, 0.2],
        ];
        let (_, cache) = mixer.forward(&inputs).unwrap();
        let gradients = mixer.backward(&cache, &upstream).unwrap();
        let epsilon = 1e-3;
        macro_rules! check_field {
            ($field:ident) => {{
                for index in 0..mixer.$field.len() {
                    let mut plus = mixer.clone();
                    let mut minus = mixer.clone();
                    plus.$field[index] += epsilon;
                    minus.$field[index] -= epsilon;
                    let numeric = (objective(&plus, &inputs, &upstream)
                        - objective(&minus, &inputs, &upstream))
                        / (2.0 * epsilon);
                    let analytic = gradients.$field[index];
                    assert!(
                        (numeric - analytic).abs() < 5e-3,
                        "{}[{index}] numeric {numeric} analytic {analytic}",
                        stringify!($field)
                    );
                }
            }};
        }
        check_field!(key_projection);
        check_field!(key_bias);
        check_field!(value_projection);
        check_field!(value_bias);
        check_field!(query_projection);
        check_field!(query_bias);
        check_field!(row_retention_projection);
        check_field!(row_retention_bias);
        check_field!(column_retention_projection);
        check_field!(column_retention_bias);
        check_field!(write_projection);
        check_field!(initial_state);
        check_field!(readout_projection);
        check_field!(skip_projection);
        check_field!(output_bias);
        let mut plus = mixer.clone();
        let mut minus = mixer.clone();
        plus.write_bias += epsilon;
        minus.write_bias -= epsilon;
        let numeric = (objective(&plus, &inputs, &upstream)
            - objective(&minus, &inputs, &upstream))
            / (2.0 * epsilon);
        assert!((numeric - gradients.write_bias).abs() < 5e-3);
        for time in 0..inputs.len() {
            for dimension in 0..inputs[time].len() {
                let mut plus = inputs.clone();
                let mut minus = inputs.clone();
                plus[time][dimension] += epsilon;
                minus[time][dimension] -= epsilon;
                let numeric = (objective(&mixer, &plus, &upstream)
                    - objective(&mixer, &minus, &upstream))
                    / (2.0 * epsilon);
                assert!((numeric - gradients.inputs[time][dimension]).abs() < 5e-3);
            }
        }
    }
}
