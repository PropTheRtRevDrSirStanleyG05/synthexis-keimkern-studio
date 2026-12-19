//! Bounded clean-room reference for instance-routed Subspace Low-Rank Adaptation (SuLoRA).
//!
//! For one input sequence, the adapter pools hidden states, scores a bank of output subspaces,
//! selects the top-r routes, and applies their softmax gates to rank-wise projections through a
//! deterministic frozen input basis. The fixed top-r identities are locally constant in the
//! backward pass; gradients still flow through selected softmax gates. Wired through
//! architecture.rs (layer draft/config) into training.rs (forward/backward, checkpoint
//! tensors) and the GPU ROSA+SuLoRA path with CPU fallback. It is distinct from both the
//! legacy multi-branch adapter and the already runnable
//! MoSLoRA A-W-B adapter.

pub const MAX_RUNNABLE_SULORA_RANK: usize = 8;
pub const MAX_RUNNABLE_SULORA_EXPERTS: usize = 32;
pub const MAX_RUNNABLE_SULORA_ALPHA: usize = 16;
const GRADIENT_CLIP: f32 = 5.0;
const BASIS_SCALE: f32 = 0.08;
const ROUTER_SCALE: f32 = 0.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuLoraConfig {
    pub rank: usize,
    /// Number of candidate output subspaces; must exceed `rank` so top-r routing is selective.
    pub expert_count: usize,
    pub alpha: usize,
}

impl SuLoraConfig {
    pub fn validate_for(self, input_width: usize) -> Result<(), String> {
        if input_width == 0
            || !(1..=MAX_RUNNABLE_SULORA_RANK).contains(&self.rank)
            || self.rank > input_width
            || !(self.rank + 1..=MAX_RUNNABLE_SULORA_EXPERTS).contains(&self.expert_count)
            || !(1..=MAX_RUNNABLE_SULORA_ALPHA).contains(&self.alpha)
        {
            return Err(format!(
                "The bounded SuLoRA reference supports rank 1–{} (no greater than input width), expert count rank+1–{}, and alpha 1–{}.",
                MAX_RUNNABLE_SULORA_RANK, MAX_RUNNABLE_SULORA_EXPERTS, MAX_RUNNABLE_SULORA_ALPHA
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SuLoraForwardCache {
    pub sequence_len: usize,
    pub mean_input: Vec<f32>,
    /// All router probabilities, before top-r sparsification.
    pub probabilities: Vec<f32>,
    /// Selected expert indices in descending probability order (ties use lower index first).
    pub selected_experts: Vec<usize>,
    /// Per-token frozen-basis projections, laid out `[time, rank]`.
    pub projections: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SuLoraGradients {
    /// Trainable output subspaces, laid out `[expert, output_width]`.
    pub subspaces: Vec<f32>,
    /// Trainable router weights, laid out `[expert, input_width]`.
    pub router: Vec<f32>,
    /// Gradient with respect to each input hidden vector.
    pub inputs: Vec<Vec<f32>>,
}

/// A project-defined residual insertion of the SuLoRA subspace-routing equations.
///
/// `input_basis` is deterministic and frozen; `subspaces` and `router` are trainable. For input
/// sequence `x_t`, let `p = softmax(router * mean_t(x_t))` and `E` be the top-r expert indices.
/// The residual for token t is `alpha * sum_{i in E}(p_i * subspace_i * (A_i · x_t))`.
/// The selected probabilities are not renormalized after top-r selection, matching the paper's
/// top-r-softmax gating description. This small reference uses one subspace vector per expert,
/// shares one rank-r input basis across the sequence, and does not implement task-specific adapter
/// banks or the paper's pretrained-model experiments.
#[derive(Debug, Clone, PartialEq)]
pub struct SuLoraAdapter {
    pub rank: usize,
    pub expert_count: usize,
    pub alpha: usize,
    pub input_width: usize,
    pub output_width: usize,
    /// Seed used only for deterministic frozen-basis and router initialization.
    pub initialization_seed: u64,
    /// Frozen seeded A basis, laid out `[rank, input_width]`.
    pub input_basis: Vec<f32>,
    /// Trainable B subspace bank, laid out `[expert, output_width]`.
    pub subspaces: Vec<f32>,
    /// Trainable instance router, laid out `[expert, input_width]`.
    pub router: Vec<f32>,
}

impl SuLoraAdapter {
    pub fn new(
        master_seed: u64,
        input_width: usize,
        output_width: usize,
        config: SuLoraConfig,
    ) -> Result<Self, String> {
        config.validate_for(input_width)?;
        if output_width == 0 {
            return Err("The SuLoRA output width must be nonzero.".into());
        }
        let initialization_seed = mix64(master_seed ^ 0x5355_4c4f_5241_0001);
        let input_basis = (0..config.rank * input_width)
            .map(|index| {
                signed_unit(initialization_seed, 0x5355_4c4f_5241_0002, index) * BASIS_SCALE
            })
            .collect();
        let router = (0..config.expert_count * input_width)
            .map(|index| {
                signed_unit(initialization_seed, 0x5355_4c4f_5241_0003, index) * ROUTER_SCALE
            })
            .collect();
        let subspaces = vec![0.0; config.expert_count * output_width];
        Ok(Self {
            rank: config.rank,
            expert_count: config.expert_count,
            alpha: config.alpha,
            input_width,
            output_width,
            initialization_seed,
            input_basis,
            subspaces,
            router,
        })
    }

    pub fn config(&self) -> SuLoraConfig {
        SuLoraConfig {
            rank: self.rank,
            expert_count: self.expert_count,
            alpha: self.alpha,
        }
    }

    /// Count trainable parameters only; the seeded input basis is frozen.
    pub fn trainable_parameter_count(&self) -> usize {
        self.subspaces.len() + self.router.len()
    }

    pub fn validate(&self, expected_input: usize, expected_output: usize) -> Result<(), String> {
        self.config().validate_for(expected_input)?;
        if self.input_width != expected_input
            || self.output_width != expected_output
            || self.input_basis.len() != self.rank * self.input_width
            || self.subspaces.len() != self.expert_count * self.output_width
            || self.router.len() != self.expert_count * self.input_width
            || self
                .input_basis
                .iter()
                .chain(&self.subspaces)
                .chain(&self.router)
                .any(|value| !value.is_finite())
        {
            return Err("SuLoRA parameter shapes or values failed validation.".into());
        }
        Ok(())
    }

    pub fn forward(
        &self,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, SuLoraForwardCache), String> {
        self.validate(self.input_width, self.output_width)?;
        if inputs.is_empty()
            || inputs.iter().any(|input| {
                input.len() != self.input_width || input.iter().any(|value| !value.is_finite())
            })
        {
            return Err(
                "SuLoRA expects a non-empty finite sequence at its configured input width.".into(),
            );
        }

        let mut mean_input = vec![0.0; self.input_width];
        for input in inputs {
            for (mean, value) in mean_input.iter_mut().zip(input) {
                *mean += *value / inputs.len() as f32;
            }
        }
        let logits = (0..self.expert_count)
            .map(|expert| {
                dot(
                    &self.router[expert * self.input_width..(expert + 1) * self.input_width],
                    &mean_input,
                )
            })
            .collect::<Vec<_>>();
        let probabilities = softmax(&logits);
        let selected_experts = top_r_indices(&probabilities, self.rank);
        let scale = self.alpha as f32;
        let mut projections = vec![0.0; inputs.len() * self.rank];
        let mut deltas = vec![vec![0.0; self.output_width]; inputs.len()];
        for (time, input) in inputs.iter().enumerate() {
            for rank_index in 0..self.rank {
                let basis_start = rank_index * self.input_width;
                let projection = dot(
                    &self.input_basis[basis_start..basis_start + self.input_width],
                    input,
                );
                projections[time * self.rank + rank_index] = projection;
                let expert = selected_experts[rank_index];
                let route_scale = scale * probabilities[expert] * projection;
                let subspace_start = expert * self.output_width;
                for output in 0..self.output_width {
                    deltas[time][output] += self.subspaces[subspace_start + output] * route_scale;
                }
            }
        }
        Ok((
            deltas,
            SuLoraForwardCache {
                sequence_len: inputs.len(),
                mean_input,
                probabilities,
                selected_experts,
                projections,
            },
        ))
    }

    pub fn backward(
        &self,
        inputs: &[Vec<f32>],
        cache: &SuLoraForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> Result<SuLoraGradients, String> {
        if inputs.len() != cache.sequence_len
            || output_gradients.len() != cache.sequence_len
            || cache.mean_input.len() != self.input_width
            || cache.probabilities.len() != self.expert_count
            || cache.selected_experts.len() != self.rank
            || cache.projections.len() != cache.sequence_len * self.rank
            || inputs.iter().any(|input| input.len() != self.input_width)
            || output_gradients.iter().any(|gradient| {
                gradient.len() != self.output_width
                    || gradient.iter().any(|value| !value.is_finite())
            })
        {
            return Err("SuLoRA backward cache or gradient shape is invalid.".into());
        }

        let mut gradients = SuLoraGradients {
            subspaces: vec![0.0; self.subspaces.len()],
            router: vec![0.0; self.router.len()],
            inputs: vec![vec![0.0; self.input_width]; inputs.len()],
        };
        let mut selected_probability_gradients = vec![0.0; self.expert_count];
        for time in 0..inputs.len() {
            for (rank_index, &expert) in cache.selected_experts.iter().enumerate() {
                let projection = cache.projections[time * self.rank + rank_index];
                let subspace_start = expert * self.output_width;
                let route_probability = cache.probabilities[expert];
                let mut projection_gradient = 0.0;
                for output in 0..self.output_width {
                    let upstream = output_gradients[time][output];
                    let subspace_index = subspace_start + output;
                    gradients.subspaces[subspace_index] +=
                        self.alpha as f32 * route_probability * projection * upstream;
                    projection_gradient += self.subspaces[subspace_index] * upstream;
                    selected_probability_gradients[expert] +=
                        self.alpha as f32 * self.subspaces[subspace_index] * projection * upstream;
                }
                projection_gradient *= self.alpha as f32 * route_probability;
                let basis_start = rank_index * self.input_width;
                for input_index in 0..self.input_width {
                    gradients.inputs[time][input_index] +=
                        projection_gradient * self.input_basis[basis_start + input_index];
                }
            }
        }

        // The selected expert identities are discrete and held fixed locally. Softmax derivatives
        // remain active for all expert logits, including unselected experts.
        let selected_probability_dot = cache
            .selected_experts
            .iter()
            .map(|&expert| cache.probabilities[expert] * selected_probability_gradients[expert])
            .sum::<f32>();
        for expert in 0..self.expert_count {
            let logit_gradient = cache.probabilities[expert]
                * (selected_probability_gradients[expert] - selected_probability_dot);
            let router_start = expert * self.input_width;
            for input_index in 0..self.input_width {
                gradients.router[router_start + input_index] =
                    logit_gradient * cache.mean_input[input_index];
                let pooled_gradient =
                    logit_gradient * self.router[router_start + input_index] / inputs.len() as f32;
                for input_gradient in &mut gradients.inputs {
                    input_gradient[input_index] += pooled_gradient;
                }
            }
        }
        Ok(gradients)
    }

    pub fn apply_gradients(&mut self, gradients: &SuLoraGradients, learning_rate: f32) {
        assert_eq!(self.subspaces.len(), gradients.subspaces.len());
        assert_eq!(self.router.len(), gradients.router.len());
        for (parameter, gradient) in self.subspaces.iter_mut().zip(&gradients.subspaces) {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
        for (parameter, gradient) in self.router.iter_mut().zip(&gradients.router) {
            *parameter -= learning_rate * gradient.clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        }
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities = logits
        .iter()
        .map(|logit| (logit - maximum).exp())
        .collect::<Vec<_>>();
    let sum = probabilities.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    probabilities.iter_mut().for_each(|value| *value /= sum);
    probabilities
}

fn top_r_indices(probabilities: &[f32], rank: usize) -> Vec<usize> {
    let mut indices = (0..probabilities.len()).collect::<Vec<_>>();
    indices.sort_by(|&left, &right| {
        probabilities[right]
            .total_cmp(&probabilities[left])
            .then_with(|| left.cmp(&right))
    });
    indices.truncate(rank);
    indices
}

fn signed_unit(seed: u64, salt: u64, index: usize) -> f32 {
    let bits = (mix64(seed ^ salt ^ index as u64) >> 40) as f32;
    2.0 * bits / ((1_u32 << 24) - 1) as f32 - 1.0
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::{SuLoraAdapter, SuLoraConfig};

    fn adapter() -> SuLoraAdapter {
        let mut adapter = SuLoraAdapter::new(
            0x5eed,
            3,
            2,
            SuLoraConfig {
                rank: 1,
                expert_count: 3,
                alpha: 2,
            },
        )
        .unwrap();
        // Keep the top-1 identity stable around the finite-difference point.
        adapter
            .router
            .copy_from_slice(&[0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
        adapter
            .subspaces
            .copy_from_slice(&[0.2, -0.4, -0.1, 0.3, 0.5, 0.2]);
        adapter
    }

    fn objective(adapter: &SuLoraAdapter, inputs: &[Vec<f32>], upstream: &[Vec<f32>]) -> f32 {
        adapter
            .forward(inputs)
            .unwrap()
            .0
            .iter()
            .zip(upstream)
            .flat_map(|(output, gradient)| output.iter().zip(gradient))
            .map(|(value, gradient)| value * gradient)
            .sum()
    }

    #[test]
    fn initialization_is_deterministic_and_the_frozen_seeded_basis_has_no_trainable_count() {
        let config = SuLoraConfig {
            rank: 2,
            expert_count: 5,
            alpha: 4,
        };
        let first = SuLoraAdapter::new(42, 4, 3, config).unwrap();
        let second = SuLoraAdapter::new(42, 4, 3, config).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.input_basis.len(), 2 * 4);
        assert_eq!(first.subspaces.len(), 5 * 3);
        assert_eq!(first.router.len(), 5 * 4);
        assert_eq!(first.trainable_parameter_count(), 5 * 3 + 5 * 4);
        assert!(first.subspaces.iter().all(|value| *value == 0.0));
        assert!(first.input_basis.iter().all(|value| value.abs() <= 0.08));
    }

    #[test]
    fn top_r_instance_routing_is_sequence_shared_and_zero_subspaces_preserve_identity() {
        let mut adapter = SuLoraAdapter::new(
            1,
            2,
            2,
            SuLoraConfig {
                rank: 2,
                expert_count: 4,
                alpha: 3,
            },
        )
        .unwrap();
        adapter.router.fill(0.0);
        let inputs = vec![vec![1.0, 0.0], vec![0.5, 0.0]];
        let (zeros, cache) = adapter.forward(&inputs).unwrap();
        assert_eq!(cache.selected_experts, vec![0, 1]);
        assert_eq!(cache.probabilities, vec![0.25; 4]);
        assert_eq!(zeros, vec![vec![0.0; 2]; 2]);

        adapter.subspaces[0] = 1.0;
        let (outputs, next_cache) = adapter.forward(&inputs).unwrap();
        assert_eq!(next_cache.selected_experts, cache.selected_experts);
        assert!(outputs[0][0].abs() > 0.0);
        assert_eq!(outputs[1][0] / outputs[0][0], 0.5);
    }

    #[test]
    fn analytic_subspace_router_and_input_gradients_match_finite_differences() {
        let adapter = adapter();
        let inputs = vec![vec![0.8, -0.3, 0.4], vec![0.6, 0.2, -0.5]];
        let upstream = vec![vec![0.4, -0.7], vec![-0.2, 0.5]];
        let (_, cache) = adapter.forward(&inputs).unwrap();
        assert_eq!(cache.selected_experts, vec![0]);
        let gradients = adapter.backward(&inputs, &cache, &upstream).unwrap();
        let epsilon = 1e-3;
        for (name, parameters, expected, edit) in [
            (
                "subspace",
                adapter.subspaces.as_slice(),
                gradients.subspaces.as_slice(),
                0_u8,
            ),
            (
                "router",
                adapter.router.as_slice(),
                gradients.router.as_slice(),
                1_u8,
            ),
        ] {
            assert_eq!(parameters.len(), expected.len());
            for (index, analytic) in expected.iter().copied().enumerate() {
                let mut plus = adapter.clone();
                let mut minus = adapter.clone();
                let (plus_values, minus_values) = if edit == 0 {
                    (&mut plus.subspaces, &mut minus.subspaces)
                } else {
                    (&mut plus.router, &mut minus.router)
                };
                plus_values[index] += epsilon;
                minus_values[index] -= epsilon;
                let numeric = (objective(&plus, &inputs, &upstream)
                    - objective(&minus, &inputs, &upstream))
                    / (2.0 * epsilon);
                assert!(
                    (numeric - analytic).abs() < 2e-4,
                    "{name}[{index}]: numeric {numeric}, analytic {analytic}"
                );
            }
        }
        for time in 0..inputs.len() {
            for dimension in 0..adapter.input_width {
                let mut plus = inputs.clone();
                let mut minus = inputs.clone();
                plus[time][dimension] += epsilon;
                minus[time][dimension] -= epsilon;
                let numeric = (objective(&adapter, &plus, &upstream)
                    - objective(&adapter, &minus, &upstream))
                    / (2.0 * epsilon);
                assert!(
                    (numeric - gradients.inputs[time][dimension]).abs() < 2e-4,
                    "input [{time}][{dimension}]: numeric {numeric}, analytic {}",
                    gradients.inputs[time][dimension]
                );
            }
        }
    }

    #[test]
    fn invalid_configs_sequences_and_gradient_shapes_are_rejected() {
        assert!(SuLoraConfig {
            rank: 0,
            expert_count: 2,
            alpha: 1
        }
        .validate_for(4)
        .is_err());
        assert!(SuLoraConfig {
            rank: 2,
            expert_count: 2,
            alpha: 1
        }
        .validate_for(4)
        .is_err());
        assert!(SuLoraConfig {
            rank: 1,
            expert_count: 33,
            alpha: 1
        }
        .validate_for(4)
        .is_err());
        assert!(SuLoraConfig {
            rank: 1,
            expert_count: 2,
            alpha: 0
        }
        .validate_for(4)
        .is_err());
        let adapter = adapter();
        assert!(adapter.forward(&[]).is_err());
        assert!(adapter.forward(&[vec![f32::NAN; 3]]).is_err());
        let inputs = vec![vec![0.1, 0.2, 0.3]];
        let (_, cache) = adapter.forward(&inputs).unwrap();
        assert!(adapter.backward(&inputs, &cache, &[vec![0.0; 3]]).is_err());
    }
}
