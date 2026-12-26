//! Bounded procedural support/query test-time training and sequence-level meta-learning.
//!
//! TTT differentiates the causal support/query objective through the inner updates for every
//! continuous model tensor. The local scalar tape computes exact reverse-mode gradients and
//! Hessian-vector products for the supported forward equations. Discrete seeds and routing choices
//! are constants; ROSA's hard sign/suffix-automaton route is piecewise constant, while its learned
//! embeddings and residual path remain differentiable. Titans/RMA layers enter the trace as an
//! exact first-order linearization at the primal point (Jacobian from the modules' exact
//! backward): inner-loop and outer gradients through them are exact at the primal point, while
//! their Hessian contribution to the pullback is zero — the modules do not expose the seeded
//! base/online state needed to replay their equations on this tape. This is a bounded procedural variant, not
//! a reproduction of the paper's selected Transformer MLP subset or its full training recipe. It is
//! distinct from the token-local TTT-E2E Hidden State recurrence implemented in `ttt_hidden_state`.

use crate::architecture::{PostStackAdapterKind, RunnableMixerKind};
use crate::multimodal::{InputModality, ProjectedMultimodalInput};
use crate::training::{RecurrentExample, RecurrentMixerLayer, SeededContextModel};

/// Maximum number of latest causal next-character pairs used for prompt-local adaptation.
pub(crate) const MAX_INNER_STEPS: usize = 7;
/// Bounded learning rate for each ephemeral full-model support update.
pub(crate) const INNER_LEARNING_RATE: f32 = 0.01;
/// Gradient clipping used for an inner update; the derivative at and beyond the boundary is zero.
const INNER_GRADIENT_CLIP: f32 = 5.0;
const ROSA_MAX_STEPS: usize = crate::rosa::MAX_ROSA_SEQUENCE_STEPS;
const LIV_MEDIA_SUMMARY_SCALE: f64 = 0.08;

#[derive(Clone, Copy)]
struct TraceNode {
    value: f64,
    tangent: f64,
    parents: [usize; 2],
    arity: u8,
    first: [f64; 2],
    // Symmetric Hessian entries: d²f/dx², d²f/dxdy, d²f/dy².
    second: [f64; 3],
}

#[derive(Default)]
struct ScalarTape {
    nodes: Vec<TraceNode>,
}

impl ScalarTape {
    fn constant(&mut self, value: f64) -> usize {
        self.nodes.push(TraceNode {
            value,
            tangent: 0.0,
            parents: [0; 2],
            arity: 0,
            first: [0.0; 2],
            second: [0.0; 3],
        });
        self.nodes.len() - 1
    }

    fn parameter(&mut self, value: f32, tangent: f32) -> usize {
        self.nodes.push(TraceNode {
            value: f64::from(value),
            tangent: f64::from(tangent),
            parents: [0; 2],
            arity: 0,
            first: [0.0; 2],
            second: [0.0; 3],
        });
        self.nodes.len() - 1
    }

    fn unary(&mut self, input: usize, value: f64, first: f64, second: f64) -> usize {
        let tangent = first * self.nodes[input].tangent;
        self.nodes.push(TraceNode {
            value,
            tangent,
            parents: [input, 0],
            arity: 1,
            first: [first, 0.0],
            second: [second, 0.0, 0.0],
        });
        self.nodes.len() - 1
    }

    fn binary(
        &mut self,
        left: usize,
        right: usize,
        value: f64,
        first: [f64; 2],
        second: [f64; 3],
    ) -> usize {
        let tangent = first[0] * self.nodes[left].tangent + first[1] * self.nodes[right].tangent;
        self.nodes.push(TraceNode {
            value,
            tangent,
            parents: [left, right],
            arity: 2,
            first,
            second,
        });
        self.nodes.len() - 1
    }

    fn add(&mut self, left: usize, right: usize) -> usize {
        self.binary(
            left,
            right,
            self.value(left) + self.value(right),
            [1.0, 1.0],
            [0.0; 3],
        )
    }

    fn sub(&mut self, left: usize, right: usize) -> usize {
        self.binary(
            left,
            right,
            self.value(left) - self.value(right),
            [1.0, -1.0],
            [0.0; 3],
        )
    }

    fn mul(&mut self, left: usize, right: usize) -> usize {
        self.binary(
            left,
            right,
            self.value(left) * self.value(right),
            [self.value(right), self.value(left)],
            [0.0, 1.0, 0.0],
        )
    }

    fn scale(&mut self, input: usize, scalar: f64) -> usize {
        let constant = self.constant(scalar);
        self.mul(input, constant)
    }

    fn tanh(&mut self, input: usize) -> usize {
        let value = self.value(input).tanh();
        let first = 1.0 - value * value;
        self.unary(input, value, first, -2.0 * value * first)
    }

    fn exp(&mut self, input: usize) -> usize {
        let value = self.value(input).exp();
        self.unary(input, value, value, value)
    }

    fn sqrt(&mut self, input: usize) -> usize {
        let value = self.value(input).sqrt();
        let first = 0.5 / value;
        let second = -0.25 / (self.value(input) * value);
        self.unary(input, value, first, second)
    }

    fn reciprocal(&mut self, input: usize) -> usize {
        let value = self.value(input);
        self.unary(
            input,
            1.0 / value,
            -1.0 / (value * value),
            2.0 / (value * value * value),
        )
    }

    fn ln(&mut self, input: usize) -> usize {
        let value = self.value(input);
        self.unary(input, value.ln(), 1.0 / value, -1.0 / (value * value))
    }

    fn sigmoid(&mut self, input: usize) -> usize {
        let x = self.value(input);
        let value = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let exp = x.exp();
            exp / (1.0 + exp)
        };
        let first = value * (1.0 - value);
        self.unary(input, value, first, first * (1.0 - 2.0 * value))
    }

    fn softplus(&mut self, input: usize) -> usize {
        let x = self.value(input);
        let sigmoid = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let exp = x.exp();
            exp / (1.0 + exp)
        };
        let value = x.max(0.0) + (-x.abs()).exp().ln_1p();
        self.unary(input, value, sigmoid, sigmoid * (1.0 - sigmoid))
    }

    fn value(&self, node: usize) -> f64 {
        self.nodes[node].value
    }

    fn backward(&self, output: usize) -> (Vec<f64>, Vec<f64>) {
        let mut adjoint = vec![0.0; self.nodes.len()];
        let mut directional_adjoint = vec![0.0; self.nodes.len()];
        adjoint[output] = 1.0;
        for index in (0..self.nodes.len()).rev() {
            let node = self.nodes[index];
            if node.arity == 0 {
                continue;
            }
            let upstream = adjoint[index];
            let directional_upstream = directional_adjoint[index];
            let tangent_left = self.nodes[node.parents[0]].tangent;
            let tangent_right = if node.arity == 2 {
                self.nodes[node.parents[1]].tangent
            } else {
                0.0
            };
            let directional_first_left = node.second[0] * tangent_left
                + if node.arity == 2 {
                    node.second[1] * tangent_right
                } else {
                    0.0
                };
            adjoint[node.parents[0]] += upstream * node.first[0];
            directional_adjoint[node.parents[0]] +=
                directional_upstream * node.first[0] + upstream * directional_first_left;
            if node.arity == 2 {
                let directional_first_right =
                    node.second[1] * tangent_left + node.second[2] * tangent_right;
                adjoint[node.parents[1]] += upstream * node.first[1];
                directional_adjoint[node.parents[1]] +=
                    directional_upstream * node.first[1] + upstream * directional_first_right;
            }
        }
        (adjoint, directional_adjoint)
    }
}

#[derive(Clone)]
struct TraceLiv {
    input_projection: Vec<usize>,
    convolution_width: usize,
    convolution_weights: Vec<usize>,
    output_projection: Vec<usize>,
}

#[derive(Clone)]
struct TraceTttHiddenState {
    input_dim: usize,
    hidden_dim: usize,
    inner_learning_rate: usize,
    qkv_projection: Vec<usize>,
    qkv_bias: Vec<usize>,
    decay_projection: Vec<usize>,
    decay_bias: Vec<usize>,
    update_projection: Vec<usize>,
    update_bias: usize,
    initial_state: Vec<usize>,
}

#[derive(Clone)]
struct TraceGatedDelta {
    qk_l2_normalization: bool,
    qkv_projection: Vec<usize>,
    qkv_bias: Vec<usize>,
    alpha_projection: Vec<usize>,
    alpha_bias: usize,
    beta_projection: Vec<usize>,
    beta_bias: usize,
}

#[derive(Clone)]
struct TraceStateMatrix {
    input_dim: usize,
    hidden_dim: usize,
    state_dim: usize,
    key_projection: Vec<usize>,
    key_bias: Vec<usize>,
    value_projection: Vec<usize>,
    value_bias: Vec<usize>,
    query_projection: Vec<usize>,
    query_bias: Vec<usize>,
    row_retention_projection: Vec<usize>,
    row_retention_bias: Vec<usize>,
    column_retention_projection: Vec<usize>,
    column_retention_bias: Vec<usize>,
    write_projection: Vec<usize>,
    write_bias: usize,
    initial_state: Vec<usize>,
    readout_projection: Vec<usize>,
    skip_projection: Vec<usize>,
    output_bias: Vec<usize>,
}

#[derive(Clone)]
struct TraceSeededTanhProjection {
    seed: u64,
    residual_rank: usize,
    input_left: Vec<usize>,
    input_right: Vec<usize>,
    recurrent_left: Vec<usize>,
    recurrent_right: Vec<usize>,
}

#[derive(Clone)]
struct TraceJepa {
    state_dim: usize,
    input_dim: usize,
    hid: usize,
    w1: Vec<usize>,
    b1: Vec<usize>,
    w2: Vec<usize>,
    b2: Vec<usize>,
}

#[derive(Clone)]
struct TraceTitans {
    memory: crate::titans::TitansMemory,
    parameters: Vec<usize>,
}

#[derive(Clone)]
struct TraceRma {
    memory: crate::rma::RmaMixer,
    parameters: Vec<usize>,
}

#[derive(Clone)]
struct TraceLayer {
    mixer_kind: RunnableMixerKind,
    input_dim: usize,
    hidden_dim: usize,
    input_weights: Vec<usize>,
    recurrent_weights: Vec<usize>,
    seeded_tanh_projection: Option<TraceSeededTanhProjection>,
    hidden_bias: Vec<usize>,
    liv: Option<TraceLiv>,
    gated_delta: Option<TraceGatedDelta>,
    state_matrix: Option<TraceStateMatrix>,
    ttt_hidden_state: Option<TraceTttHiddenState>,
    rosa: Option<TraceRosa>,
    jepa: Option<TraceJepa>,
    titans: Option<TraceTitans>,
    rma: Option<TraceRma>,
}

#[derive(Clone)]
struct TraceAdapter {
    rank: usize,
    seed_count: usize,
    input_width: usize,
    output_width: usize,
    input_factors: Vec<usize>,
    output_factors: Vec<usize>,
}

#[derive(Clone)]
struct TraceMosLora {
    rank: usize,
    alpha: usize,
    input_width: usize,
    output_width: usize,
    input_factors: Vec<usize>,
    mixer: Vec<usize>,
    output_factors: Vec<usize>,
}

#[derive(Clone)]
struct TraceRosa {
    embedding_zero: Vec<usize>,
    embedding_one: Vec<usize>,
    input_gradient_tau_micros: u32,
}

#[derive(Clone)]
struct TraceSuLora {
    rank: usize,
    expert_count: usize,
    alpha: usize,
    input_width: usize,
    output_width: usize,
    input_basis: Vec<f32>,
    subspaces: Vec<usize>,
    router: Vec<usize>,
}

#[derive(Clone)]
struct TraceModel {
    seed: u64,
    rank: usize,
    coefficients: Vec<usize>,
    bias: Vec<usize>,
    mixer: TraceMixer,
    media_projectors: Option<TraceMediaProjectors>,
}

#[derive(Clone)]
struct TraceMediaProjectors {
    embedding_dim: usize,
    image: Vec<usize>,
    audio: Vec<usize>,
    video: Vec<usize>,
}

impl TraceMediaProjectors {
    fn matrix(&self, modality: InputModality) -> &[usize] {
        match modality {
            InputModality::ImagePatch => &self.image,
            InputModality::AudioChunk => &self.audio,
            InputModality::VideoFramePatch => &self.video,
        }
    }
}

#[derive(Clone)]
struct TraceMixer {
    mixer_kind: RunnableMixerKind,
    embedding_dim: usize,
    hidden_dim: usize,
    embeddings: Vec<usize>,
    first_layer: TraceLayer,
    additional_layers: Vec<TraceLayer>,
    adapter: Option<TraceAdapter>,
    moslora_adapter: Option<TraceMosLora>,
    rosa_adapter: Option<TraceRosa>,
    sulora_adapter: Option<TraceSuLora>,
    sulora_stack_position: Option<usize>,
    adapter_order: Vec<PostStackAdapterKind>,
}

fn take_indices(parameters: &[usize], cursor: &mut usize, length: usize) -> Vec<usize> {
    let start = *cursor;
    *cursor += length;
    parameters[start..*cursor].to_vec()
}

fn trace_layer(
    layer: &RecurrentMixerLayer,
    parameters: &[usize],
    cursor: &mut usize,
) -> TraceLayer {
    let input_weights = take_indices(parameters, cursor, layer.input_weights.len());
    let recurrent_weights = take_indices(parameters, cursor, layer.recurrent_weights.len());
    let seeded_tanh_projection =
        layer
            .seeded_tanh_projection
            .as_ref()
            .map(|projection| TraceSeededTanhProjection {
                seed: projection.seed,
                residual_rank: projection.residual_rank,
                input_left: take_indices(parameters, cursor, projection.input_left.len()),
                input_right: take_indices(parameters, cursor, projection.input_right.len()),
                recurrent_left: take_indices(parameters, cursor, projection.recurrent_left.len()),
                recurrent_right: take_indices(parameters, cursor, projection.recurrent_right.len()),
            });
    let hidden_bias = take_indices(parameters, cursor, layer.hidden_bias.len());
    let liv = layer.liv.as_ref().map(|mixer| TraceLiv {
        input_projection: take_indices(parameters, cursor, mixer.input_projection.len()),
        convolution_width: mixer.convolution_width,
        convolution_weights: take_indices(parameters, cursor, mixer.convolution_weights.len()),
        output_projection: take_indices(parameters, cursor, mixer.output_projection.len()),
    });
    let gated_delta = layer.gated_delta.as_ref().map(|mixer| TraceGatedDelta {
        qk_l2_normalization: mixer.qk_l2_normalization,
        qkv_projection: take_indices(parameters, cursor, mixer.qkv_projection.len()),
        qkv_bias: take_indices(parameters, cursor, mixer.qkv_bias.len()),
        alpha_projection: take_indices(parameters, cursor, mixer.alpha_projection.len()),
        beta_projection: take_indices(parameters, cursor, mixer.beta_projection.len()),
        alpha_bias: take_indices(parameters, cursor, 1)[0],
        beta_bias: take_indices(parameters, cursor, 1)[0],
    });
    let state_matrix = layer.state_matrix.as_ref().map(|mixer| TraceStateMatrix {
        input_dim: mixer.input_dim,
        hidden_dim: mixer.hidden_dim,
        state_dim: mixer.state_dim,
        key_projection: take_indices(parameters, cursor, mixer.key_projection.len()),
        key_bias: take_indices(parameters, cursor, mixer.key_bias.len()),
        value_projection: take_indices(parameters, cursor, mixer.value_projection.len()),
        value_bias: take_indices(parameters, cursor, mixer.value_bias.len()),
        query_projection: take_indices(parameters, cursor, mixer.query_projection.len()),
        query_bias: take_indices(parameters, cursor, mixer.query_bias.len()),
        row_retention_projection: take_indices(
            parameters,
            cursor,
            mixer.row_retention_projection.len(),
        ),
        row_retention_bias: take_indices(parameters, cursor, mixer.row_retention_bias.len()),
        column_retention_projection: take_indices(
            parameters,
            cursor,
            mixer.column_retention_projection.len(),
        ),
        column_retention_bias: take_indices(parameters, cursor, mixer.column_retention_bias.len()),
        write_projection: take_indices(parameters, cursor, mixer.write_projection.len()),
        write_bias: take_indices(parameters, cursor, 1)[0],
        initial_state: take_indices(parameters, cursor, mixer.initial_state.len()),
        readout_projection: take_indices(parameters, cursor, mixer.readout_projection.len()),
        skip_projection: take_indices(parameters, cursor, mixer.skip_projection.len()),
        output_bias: take_indices(parameters, cursor, mixer.output_bias.len()),
    });
    let ttt_hidden_state = layer
        .ttt_hidden_state
        .as_ref()
        .map(|mixer| TraceTttHiddenState {
            input_dim: mixer.input_dim,
            hidden_dim: mixer.hidden_dim,
            qkv_projection: take_indices(parameters, cursor, mixer.qkv_projection.len()),
            qkv_bias: take_indices(parameters, cursor, mixer.qkv_bias.len()),
            decay_projection: take_indices(parameters, cursor, mixer.decay_projection.len()),
            decay_bias: take_indices(parameters, cursor, mixer.decay_bias.len()),
            update_projection: take_indices(parameters, cursor, mixer.update_projection.len()),
            initial_state: take_indices(parameters, cursor, mixer.initial_state.len()),
            update_bias: take_indices(parameters, cursor, 1)[0],
            inner_learning_rate: take_indices(parameters, cursor, 1)[0],
        });
    let rosa = layer.rosa.as_ref().map(|mixer| TraceRosa {
        embedding_zero: take_indices(parameters, cursor, mixer.embedding_zero.len()),
        embedding_one: take_indices(parameters, cursor, mixer.embedding_one.len()),
        input_gradient_tau_micros: mixer.input_gradient_tau_micros,
    });
    let jepa = layer.jepa.as_ref().map(|predictor| TraceJepa {
        state_dim: predictor.state_dim,
        input_dim: predictor.input_dim,
        hid: predictor.hid,
        w1: take_indices(parameters, cursor, predictor.w1.len()),
        b1: take_indices(parameters, cursor, predictor.b1.len()),
        w2: take_indices(parameters, cursor, predictor.w2.len()),
        b2: take_indices(parameters, cursor, predictor.b2.len()),
    });
    // Visit order in training: JEPA, then Titans, then RMA. The JEPA EMA
    // target copy is stop-gradient and consumes no parameter indices.
    let titans = layer.titans.as_ref().map(|memory| TraceTitans {
        parameters: take_indices(parameters, cursor, memory.parameter_count()),
        memory: memory.clone(),
    });
    let rma = layer.rma.as_ref().map(|memory| TraceRma {
        parameters: take_indices(parameters, cursor, memory.parameter_count()),
        memory: memory.clone(),
    });
    TraceLayer {
        mixer_kind: layer.mixer_kind,
        input_dim: layer.input_dim,
        hidden_dim: layer.hidden_dim,
        input_weights,
        recurrent_weights,
        seeded_tanh_projection,
        hidden_bias,
        liv,
        gated_delta,
        state_matrix,
        ttt_hidden_state,
        rosa,
        jepa,
        titans,
        rma,
    }
}

fn trace_projector(
    values: &[f32],
    modality: InputModality,
    supported_modalities: &[InputModality],
    parameter_nodes: &[usize],
    cursor: &mut usize,
    tape: &mut ScalarTape,
) -> Vec<usize> {
    if supported_modalities.contains(&modality) {
        take_indices(parameter_nodes, cursor, values.len())
    } else {
        values
            .iter()
            .map(|&value| tape.constant(f64::from(value)))
            .collect()
    }
}

fn trace_model(
    model: &SeededContextModel,
    parameter_nodes: &[usize],
    multimodal_input: Option<&ProjectedMultimodalInput>,
    tape: &mut ScalarTape,
) -> TraceModel {
    let mut cursor = 0;
    let mut supported_modalities = Vec::new();
    if let Some(media) = multimodal_input {
        for token in &media.tokens {
            if !supported_modalities.contains(&token.modality) {
                supported_modalities.push(token.modality);
            }
        }
    }
    let coefficients = take_indices(parameter_nodes, &mut cursor, model.coefficients.len());
    let bias = take_indices(parameter_nodes, &mut cursor, model.bias.len());
    let mixer = model
        .recurrent
        .as_ref()
        .expect("TTT autodiff requires recurrent parameters");
    let embeddings = take_indices(parameter_nodes, &mut cursor, mixer.embeddings.len());
    let first_layer = trace_layer(
        &RecurrentMixerLayer {
            mixer_kind: mixer.mixer_kind,
            input_dim: mixer.embedding_dim,
            hidden_dim: mixer.hidden_dim,
            input_weights: mixer.input_weights.clone(),
            recurrent_weights: mixer.recurrent_weights.clone(),
            seeded_tanh_projection: mixer.seeded_tanh_projection.clone(),
            hidden_bias: mixer.hidden_bias.clone(),
            liv: mixer.liv.clone(),
            gated_delta: mixer.gated_delta.clone(),
            state_matrix: mixer.state_matrix.clone(),
            ttt_hidden_state: mixer.ttt_hidden_state.clone(),
            rosa: mixer.rosa.clone(),
            jepa: mixer.jepa.clone(),
            jepa_ema: mixer.jepa_ema.clone(),
            titans: mixer.titans.clone(),
            rma: mixer.rma.clone(),
        },
        parameter_nodes,
        &mut cursor,
    );
    let additional_layers = mixer
        .additional_layers
        .iter()
        .map(|layer| trace_layer(layer, parameter_nodes, &mut cursor))
        .collect();
    let adapter = mixer.adapter.as_ref().map(|adapter| TraceAdapter {
        rank: adapter.rank,
        seed_count: adapter.seed_count,
        input_width: adapter.input_width,
        output_width: adapter.output_width,
        input_factors: take_indices(parameter_nodes, &mut cursor, adapter.input_factors.len()),
        output_factors: take_indices(parameter_nodes, &mut cursor, adapter.output_factors.len()),
    });
    let moslora_adapter = mixer.moslora_adapter.as_ref().map(|adapter| TraceMosLora {
        rank: adapter.rank,
        alpha: adapter.alpha,
        input_width: adapter.input_width,
        output_width: adapter.output_width,
        input_factors: take_indices(parameter_nodes, &mut cursor, adapter.input_factors.len()),
        mixer: take_indices(parameter_nodes, &mut cursor, adapter.mixer.len()),
        output_factors: take_indices(parameter_nodes, &mut cursor, adapter.output_factors.len()),
    });
    let rosa_adapter = mixer.rosa_adapter.as_ref().map(|adapter| TraceRosa {
        embedding_zero: take_indices(parameter_nodes, &mut cursor, adapter.embedding_zero.len()),
        embedding_one: take_indices(parameter_nodes, &mut cursor, adapter.embedding_one.len()),
        input_gradient_tau_micros: adapter.input_gradient_tau_micros,
    });
    let sulora_adapter = mixer.sulora_adapter.as_ref().map(|adapter| TraceSuLora {
        rank: adapter.rank,
        expert_count: adapter.expert_count,
        alpha: adapter.alpha,
        input_width: adapter.input_width,
        output_width: adapter.output_width,
        input_basis: adapter.input_basis.clone(),
        subspaces: take_indices(parameter_nodes, &mut cursor, adapter.subspaces.len()),
        router: take_indices(parameter_nodes, &mut cursor, adapter.router.len()),
    });
    let media_projectors = model
        .media_projectors
        .as_ref()
        .map(|projectors| TraceMediaProjectors {
            embedding_dim: projectors.embedding_dim,
            image: trace_projector(
                &projectors.image,
                InputModality::ImagePatch,
                &supported_modalities,
                parameter_nodes,
                &mut cursor,
                tape,
            ),
            audio: trace_projector(
                &projectors.audio,
                InputModality::AudioChunk,
                &supported_modalities,
                parameter_nodes,
                &mut cursor,
                tape,
            ),
            video: trace_projector(
                &projectors.video,
                InputModality::VideoFramePatch,
                &supported_modalities,
                parameter_nodes,
                &mut cursor,
                tape,
            ),
        });
    debug_assert_eq!(cursor, parameter_nodes.len());
    TraceModel {
        seed: model.seed,
        rank: model.rank,
        coefficients,
        bias,
        media_projectors,
        mixer: TraceMixer {
            mixer_kind: mixer.mixer_kind,
            embedding_dim: mixer.embedding_dim,
            hidden_dim: mixer.hidden_dim,
            embeddings,
            first_layer,
            additional_layers,
            adapter,
            moslora_adapter,
            rosa_adapter,
            sulora_adapter,
            sulora_stack_position: mixer.sulora_stack_position,
            adapter_order: mixer.adapter_order.clone(),
        },
    }
}

fn zero_vector(tape: &mut ScalarTape, width: usize) -> Vec<usize> {
    (0..width).map(|_| tape.constant(0.0)).collect()
}

fn dot(tape: &mut ScalarTape, left: &[usize], right: &[usize]) -> usize {
    debug_assert_eq!(left.len(), right.len());
    let mut sum = tape.constant(0.0);
    for (&a, &b) in left.iter().zip(right) {
        let product = tape.mul(a, b);
        sum = tape.add(sum, product);
    }
    sum
}

fn trace_tanh_projection_weight(
    tape: &mut ScalarTape,
    layer: &TraceLayer,
    row: usize,
    column: usize,
    columns: usize,
    recurrent: bool,
) -> usize {
    let index = row * columns + column;
    let Some(projection) = &layer.seeded_tanh_projection else {
        return if recurrent {
            layer.recurrent_weights[index]
        } else {
            layer.input_weights[index]
        };
    };
    let base = if recurrent {
        crate::training::seeded_tanh_recurrent_base_weight(projection.seed, index)
    } else {
        crate::training::seeded_tanh_input_base_weight(projection.seed, index)
    };
    let mut weight = tape.constant(f64::from(base));
    let (left, right) = if recurrent {
        (&projection.recurrent_left, &projection.recurrent_right)
    } else {
        (&projection.input_left, &projection.input_right)
    };
    for rank in 0..projection.residual_rank {
        let left_index = row * projection.residual_rank + rank;
        let right_index = rank * columns + column;
        let residual = tape.mul(left[left_index], right[right_index]);
        weight = tape.add(weight, residual);
    }
    weight
}

fn trace_layer_forward(
    layer: &TraceLayer,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let hidden_dim = layer.hidden_dim;
    let input_dim = layer.input_dim;
    match layer.mixer_kind {
        RunnableMixerKind::TanhRnn => {
            let mut outputs = Vec::with_capacity(inputs.len());
            let mut previous = zero_vector(tape, hidden_dim);
            for input in inputs {
                let mut output = Vec::with_capacity(hidden_dim);
                for unit in 0..hidden_dim {
                    let mut preactivation = tape.constant(0.0);
                    for (dimension, &input_value) in input.iter().enumerate() {
                        let weight = trace_tanh_projection_weight(
                            tape, layer, unit, dimension, input_dim, false,
                        );
                        let product = tape.mul(weight, input_value);
                        preactivation = tape.add(preactivation, product);
                    }
                    for (dimension, &previous_value) in previous.iter().enumerate() {
                        let weight = trace_tanh_projection_weight(
                            tape, layer, unit, dimension, hidden_dim, true,
                        );
                        let product = tape.mul(weight, previous_value);
                        preactivation = tape.add(preactivation, product);
                    }
                    preactivation = tape.add(preactivation, layer.hidden_bias[unit]);
                    output.push(tape.tanh(preactivation));
                }
                previous = output.clone();
                outputs.push(output);
            }
            outputs
        }
        RunnableMixerKind::LivConvolution => trace_liv_forward(
            layer.liv.as_ref().expect("validated LIV parameters"),
            input_dim,
            hidden_dim,
            inputs,
            tape,
        ),
        RunnableMixerKind::GatedDeltaNet => trace_gated_delta_forward(
            layer
                .gated_delta
                .as_ref()
                .expect("validated Gated DeltaNet parameters"),
            input_dim,
            hidden_dim,
            inputs,
            tape,
        ),
        RunnableMixerKind::StateMatrix => trace_state_matrix_forward(
            layer
                .state_matrix
                .as_ref()
                .expect("validated State Matrix parameters"),
            inputs,
            tape,
        ),
        RunnableMixerKind::TttE2eHiddenState => trace_ttt_hidden_state_forward(
            layer
                .ttt_hidden_state
                .as_ref()
                .expect("validated TTT-E2E Hidden State tensors"),
            inputs,
            tape,
        ),
        RunnableMixerKind::JepaPredictor => {
            let predictor = layer
                .jepa
                .as_ref()
                .expect("JEPA predictor parameters required");
            let mut outputs = Vec::with_capacity(inputs.len());
            let mut previous = zero_vector(tape, predictor.state_dim);
            let joined_dim = predictor.state_dim + predictor.input_dim;
            for input in inputs {
                let mut hidden = Vec::with_capacity(predictor.hid);
                for unit in 0..predictor.hid {
                    let mut activation = predictor.b1[unit];
                    for (dimension, &state) in previous.iter().enumerate() {
                        let product = tape.mul(predictor.w1[unit * joined_dim + dimension], state);
                        activation = tape.add(activation, product);
                    }
                    for (dimension, &input_value) in input.iter().enumerate() {
                        let product = tape.mul(
                            predictor.w1[unit * joined_dim + predictor.state_dim + dimension],
                            input_value,
                        );
                        activation = tape.add(activation, product);
                    }
                    hidden.push(tape.tanh(activation));
                }
                let mut output = predictor.b2.clone();
                for (state, output_value) in output.iter_mut().enumerate() {
                    for unit in 0..predictor.hid {
                        let product =
                            tape.mul(predictor.w2[state * predictor.hid + unit], hidden[unit]);
                        *output_value = tape.add(*output_value, product);
                    }
                }
                previous = output.clone();
                outputs.push(output);
            }
            outputs
        }
        RunnableMixerKind::Rosa => trace_rosa_forward(
            layer.rosa.as_ref().expect("validated ROSA parameters"),
            inputs,
            tape,
        ),
        RunnableMixerKind::Titans => {
            let titans = layer.titans.as_ref().expect("validated Titans parameters");
            let primal_inputs: Vec<Vec<f32>> = inputs
                .iter()
                .map(|step| step.iter().map(|&node| tape.value(node) as f32).collect())
                .collect();
            let (primal_outputs, cache) = titans.memory.forward_sequence(&primal_inputs);
            trace_linearized_forward(
                inputs,
                &primal_inputs,
                &primal_outputs,
                &titans.parameters,
                &titans.memory.params_flat(),
                |basis| {
                    let (d_inputs, d_params) = titans.memory.backward(&cache, basis);
                    (d_inputs, d_params)
                },
                tape,
            )
        }
        RunnableMixerKind::Rma => {
            let rma = layer.rma.as_ref().expect("validated RMA parameters");
            let primal_inputs: Vec<Vec<f32>> = inputs
                .iter()
                .map(|step| step.iter().map(|&node| tape.value(node) as f32).collect())
                .collect();
            let (primal_outputs, cache) = rma.memory.forward_sequence(&primal_inputs);
            trace_linearized_forward(
                inputs,
                &primal_inputs,
                &primal_outputs,
                &rma.parameters,
                &rma.memory.params_flat(),
                |basis| {
                    let (d_inputs, d_params) = rma.memory.backward(&cache, basis);
                    (d_inputs, d_params)
                },
                tape,
            )
        }
    }
}

/// Exact first-order linearization of a sequence layer at the primal point:
/// `out = primal_out + J_in (in - primal_in) + J_param (param - primal_param)`,
/// with Jacobian rows from the module's exact backward on basis vectors.
/// Gradients at the primal point are exact; second derivatives are zero.
fn trace_linearized_forward(
    inputs: &[Vec<usize>],
    primal_inputs: &[Vec<f32>],
    primal_outputs: &[Vec<f32>],
    parameter_nodes: &[usize],
    primal_parameters: &[f32],
    mut backward: impl FnMut(&[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<f32>),
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let steps = primal_outputs.len();
    let dim = primal_outputs.first().map_or(0, Vec::len);
    let mut outputs = Vec::with_capacity(steps);
    for time in 0..steps {
        let mut row = Vec::with_capacity(dim);
        for state in 0..dim {
            let mut basis = vec![vec![0.0; dim]; steps];
            basis[time][state] = 1.0;
            let (d_inputs, d_params) = backward(&basis);
            let mut node = tape.constant(f64::from(primal_outputs[time][state]));
            for (input_time, gradients) in d_inputs.iter().enumerate() {
                for (dimension, gradient) in gradients.iter().copied().enumerate() {
                    if gradient != 0.0 {
                        let primal = tape.constant(f64::from(primal_inputs[input_time][dimension]));
                        let centered = tape.sub(inputs[input_time][dimension], primal);
                        let term = tape.scale(centered, f64::from(gradient));
                        node = tape.add(node, term);
                    }
                }
            }
            for (index, gradient) in d_params.iter().copied().enumerate() {
                if gradient != 0.0 {
                    let primal = tape.constant(f64::from(primal_parameters[index]));
                    let centered = tape.sub(parameter_nodes[index], primal);
                    let term = tape.scale(centered, f64::from(gradient));
                    node = tape.add(node, term);
                }
            }
            row.push(node);
        }
        outputs.push(row);
    }
    outputs
}

fn trace_rosa_forward(
    mixer: &TraceRosa,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let start = inputs.len().saturating_sub(ROSA_MAX_STEPS);
    let primal_inputs = inputs[start..]
        .iter()
        .map(|step| {
            step.iter()
                .map(|&value| tape.value(value) as f32)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rosa = crate::rosa::RosaInspiredAdapter {
        embedding_zero: mixer
            .embedding_zero
            .iter()
            .map(|&index| tape.value(index) as f32)
            .collect(),
        embedding_one: mixer
            .embedding_one
            .iter()
            .map(|&index| tape.value(index) as f32)
            .collect(),
        input_gradient_tau_micros: mixer.input_gradient_tau_micros,
    };
    let (_, cache) = rosa
        .forward(&primal_inputs)
        .expect("validated bounded ROSA recurrence sequence");
    let mut outputs = inputs.to_vec();
    for (time, route) in cache.indices.iter().enumerate() {
        for (channel, index) in route.iter().copied().enumerate() {
            let embedding = match index {
                0 => Some(mixer.embedding_zero[channel]),
                1 => Some(mixer.embedding_one[channel]),
                _ => None,
            };
            if let Some(embedding) = embedding {
                let output_index = start + time;
                outputs[output_index][channel] =
                    tape.add(outputs[output_index][channel], embedding);
            }
        }
    }
    outputs
}

fn trace_liv_forward(
    mixer: &TraceLiv,
    input_dim: usize,
    hidden_dim: usize,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let projection_block = hidden_dim * input_dim;
    let mut outputs = Vec::with_capacity(inputs.len());
    let mut gated_inputs: Vec<Vec<usize>> = Vec::with_capacity(inputs.len());
    for (time, input) in inputs.iter().enumerate() {
        let mut gate_b = Vec::with_capacity(hidden_dim);
        let mut gate_c = Vec::with_capacity(hidden_dim);
        let mut content = Vec::with_capacity(hidden_dim);
        for unit in 0..hidden_dim {
            let start = unit * input_dim;
            gate_b.push(dot(
                tape,
                &mixer.input_projection[start..start + input_dim],
                input,
            ));
            let start_c = projection_block + unit * input_dim;
            gate_c.push(dot(
                tape,
                &mixer.input_projection[start_c..start_c + input_dim],
                input,
            ));
            let start_content = 2 * projection_block + unit * input_dim;
            content.push(dot(
                tape,
                &mixer.input_projection[start_content..start_content + input_dim],
                input,
            ));
        }
        let mut gated = Vec::with_capacity(hidden_dim);
        for unit in 0..hidden_dim {
            gated.push(tape.mul(gate_b[unit], content[unit]));
        }
        let mut convolution = zero_vector(tape, hidden_dim);
        for unit in 0..hidden_dim {
            for tap in 0..mixer.convolution_width {
                let source = time as isize + tap as isize - (mixer.convolution_width as isize - 1);
                if source >= 0 {
                    let source_time = source as usize;
                    let source_value = if source_time == time {
                        gated[unit]
                    } else {
                        gated_inputs[source_time][unit]
                    };
                    let product = tape.mul(
                        mixer.convolution_weights[unit * mixer.convolution_width + tap],
                        source_value,
                    );
                    convolution[unit] = tape.add(convolution[unit], product);
                }
            }
        }
        let mut gated_convolution = Vec::with_capacity(hidden_dim);
        for unit in 0..hidden_dim {
            gated_convolution.push(tape.mul(gate_c[unit], convolution[unit]));
        }
        let mut output = zero_vector(tape, hidden_dim);
        for (row, output_value) in output.iter_mut().enumerate() {
            for (column, &input_value) in gated_convolution.iter().enumerate() {
                let product = tape.mul(
                    mixer.output_projection[row * hidden_dim + column],
                    input_value,
                );
                *output_value = tape.add(*output_value, product);
            }
        }
        gated_inputs.push(gated);
        outputs.push(output);
    }
    outputs
}

fn trace_gated_delta_forward(
    mixer: &TraceGatedDelta,
    input_dim: usize,
    hidden_dim: usize,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let block = hidden_dim * input_dim;
    let mut state = vec![tape.constant(0.0); hidden_dim * hidden_dim];
    let mut outputs = Vec::with_capacity(inputs.len());
    for input in inputs {
        let mut projections = vec![tape.constant(0.0); 3 * hidden_dim];
        for projection in 0..3 {
            for row in 0..hidden_dim {
                let start = projection * block + row * input_dim;
                let raw = dot(tape, &mixer.qkv_projection[start..start + input_dim], input);
                projections[projection * hidden_dim + row] =
                    tape.add(raw, mixer.qkv_bias[projection * hidden_dim + row]);
            }
        }
        let query_activation = projections[..hidden_dim]
            .iter()
            .map(|&value| tape.tanh(value))
            .collect::<Vec<_>>();
        let key_activation = projections[hidden_dim..2 * hidden_dim]
            .iter()
            .map(|&value| tape.tanh(value))
            .collect::<Vec<_>>();
        let query = if mixer.qk_l2_normalization {
            trace_l2_normalize(tape, &query_activation)
        } else {
            query_activation
        };
        let key = if mixer.qk_l2_normalization {
            trace_l2_normalize(tape, &key_activation)
        } else {
            key_activation
        };
        let value = projections[2 * hidden_dim..3 * hidden_dim]
            .iter()
            .map(|&value| tape.tanh(value))
            .collect::<Vec<_>>();
        let alpha_projection = dot(tape, &mixer.alpha_projection, input);
        let alpha_pre = tape.add(alpha_projection, mixer.alpha_bias);
        let alpha = tape.sigmoid(alpha_pre);
        let beta_projection = dot(tape, &mixer.beta_projection, input);
        let beta_pre = tape.add(beta_projection, mixer.beta_bias);
        let beta = tape.sigmoid(beta_pre);

        let previous_state = state;
        let mut next_state = vec![tape.constant(0.0); hidden_dim * hidden_dim];
        for (row, &value_row) in value.iter().enumerate() {
            let row_start = row * hidden_dim;
            let key_projection = dot(
                tape,
                &previous_state[row_start..row_start + hidden_dim],
                &key,
            );
            for column in 0..hidden_dim {
                let old_minus = tape.mul(key_projection, key[column]);
                let removal = tape.mul(beta, old_minus);
                let retained = tape.sub(previous_state[row_start + column], removal);
                let alpha_retained = tape.mul(alpha, retained);
                let write = tape.mul(beta, value_row);
                let write = tape.mul(write, key[column]);
                next_state[row_start + column] = tape.add(alpha_retained, write);
            }
        }
        let mut output = Vec::with_capacity(hidden_dim);
        for row in 0..hidden_dim {
            output.push(dot(
                tape,
                &next_state[row * hidden_dim..(row + 1) * hidden_dim],
                &query,
            ));
        }
        state = next_state;
        outputs.push(output);
    }
    outputs
}

fn trace_l2_normalize(tape: &mut ScalarTape, vector: &[usize]) -> Vec<usize> {
    let mut squared_norm = tape.constant(1.0e-6);
    for &value in vector {
        let square = tape.mul(value, value);
        squared_norm = tape.add(squared_norm, square);
    }
    let norm = tape.sqrt(squared_norm);
    let inverse_norm = tape.reciprocal(norm);
    vector
        .iter()
        .map(|&value| tape.mul(value, inverse_norm))
        .collect()
}

fn trace_ttt_hidden_state_forward(
    mixer: &TraceTttHiddenState,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let width = mixer.hidden_dim;
    let input_dim = mixer.input_dim;
    let block = width * input_dim;
    let scale = 1.0 / (width as f64).sqrt();
    let step_rate = mixer.inner_learning_rate;
    let mut state = mixer.initial_state.clone();
    let mut outputs = Vec::with_capacity(inputs.len());
    for input in inputs {
        let mut projected = vec![tape.constant(0.0); 3 * width];
        for projection in 0..3 {
            for row in 0..width {
                let start = projection * block + row * input_dim;
                let raw = dot(tape, &mixer.qkv_projection[start..start + input_dim], input);
                let biased = tape.add(raw, mixer.qkv_bias[projection * width + row]);
                projected[projection * width + row] = tape.tanh(biased);
            }
        }
        let query = projected[..width].to_vec();
        let key = projected[width..2 * width].to_vec();
        let value = projected[2 * width..].to_vec();
        let mut decay = Vec::with_capacity(width);
        for row in 0..width {
            let raw = dot(
                tape,
                &mixer.decay_projection[row * input_dim..(row + 1) * input_dim],
                input,
            );
            let biased = tape.add(raw, mixer.decay_bias[row]);
            decay.push(tape.sigmoid(biased));
        }
        let update_raw = dot(tape, &mixer.update_projection, input);
        let update_pre = tape.add(update_raw, mixer.update_bias);
        let update_gate = tape.sigmoid(update_pre);
        let eta = tape.mul(step_rate, update_gate);
        let previous_state = state;
        let mut next_state = vec![tape.constant(0.0); width * width];
        for row in 0..width {
            let row_start = row * width;
            let prediction = dot(tape, &previous_state[row_start..row_start + width], &key);
            let error = tape.sub(value[row], prediction);
            for column in 0..width {
                let retained = tape.mul(decay[row], previous_state[row_start + column]);
                let write = tape.mul(eta, error);
                let write = tape.mul(write, key[column]);
                next_state[row_start + column] = tape.add(retained, write);
            }
        }
        let mut output = Vec::with_capacity(width);
        for row in 0..width {
            let raw = dot(tape, &next_state[row * width..(row + 1) * width], &query);
            let scaled = tape.scale(raw, scale);
            output.push(tape.tanh(scaled));
        }
        state = next_state;
        outputs.push(output);
    }
    outputs
}

fn trace_state_matrix_forward(
    mixer: &TraceStateMatrix,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let d = mixer.state_dim;
    let mut state = mixer.initial_state.clone();
    let mut outputs = Vec::with_capacity(inputs.len());
    for input in inputs {
        let project = |weights: &[usize], bias: &[usize], tape: &mut ScalarTape| {
            (0..d)
                .map(|row| {
                    let raw = dot(
                        tape,
                        &weights[row * mixer.input_dim..(row + 1) * mixer.input_dim],
                        input,
                    );
                    tape.add(raw, bias[row])
                })
                .collect::<Vec<_>>()
        };
        let key_pre = project(&mixer.key_projection, &mixer.key_bias, tape);
        let value_pre = project(&mixer.value_projection, &mixer.value_bias, tape);
        let query_pre = project(&mixer.query_projection, &mixer.query_bias, tape);
        let row_pre = project(
            &mixer.row_retention_projection,
            &mixer.row_retention_bias,
            tape,
        );
        let column_pre = project(
            &mixer.column_retention_projection,
            &mixer.column_retention_bias,
            tape,
        );
        let key = key_pre
            .iter()
            .map(|&value| tape.tanh(value))
            .collect::<Vec<_>>();
        let value = value_pre
            .iter()
            .map(|&value| tape.tanh(value))
            .collect::<Vec<_>>();
        let query = query_pre
            .iter()
            .map(|&value| tape.tanh(value))
            .collect::<Vec<_>>();
        let row_retention = row_pre
            .iter()
            .map(|&value| tape.sigmoid(value))
            .collect::<Vec<_>>();
        let column_retention = column_pre
            .iter()
            .map(|&value| tape.sigmoid(value))
            .collect::<Vec<_>>();
        let write = dot(tape, &mixer.write_projection, input);
        let write = tape.add(write, mixer.write_bias);
        let write = tape.sigmoid(write);
        let previous_state = state;
        let mut next_state = vec![tape.constant(0.0); d * d];
        for row in 0..d {
            for column in 0..d {
                let index = row * d + column;
                let retention = tape.mul(row_retention[row], column_retention[column]);
                let retained = tape.mul(retention, previous_state[index]);
                let write_value = tape.mul(write, value[row]);
                let write_value = tape.mul(write_value, key[column]);
                next_state[index] = tape.add(retained, write_value);
            }
        }
        let mut read = vec![tape.constant(0.0); d];
        for row in 0..d {
            for column in 0..d {
                let value = tape.mul(next_state[row * d + column], query[column]);
                read[row] = tape.add(read[row], value);
            }
        }
        let mut output = Vec::with_capacity(mixer.hidden_dim);
        for row in 0..mixer.hidden_dim {
            let mut pre = mixer.output_bias[row];
            let readout = dot(
                tape,
                &mixer.readout_projection[row * d..(row + 1) * d],
                &read,
            );
            pre = tape.add(pre, readout);
            let skip = dot(
                tape,
                &mixer.skip_projection[row * mixer.input_dim..(row + 1) * mixer.input_dim],
                input,
            );
            pre = tape.add(pre, skip);
            output.push(tape.tanh(pre));
        }
        state = next_state;
        outputs.push(output);
    }
    outputs
}

impl ScalarTape {
    fn negate(&mut self, input: usize) -> usize {
        self.unary(input, -self.value(input), -1.0, 0.0)
    }
}

impl ScalarTape {}

fn trace_multimodal_embeddings(
    model: &TraceModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let mixer = &model.mixer;
    let text = example
        .context_ids
        .iter()
        .map(|&token| {
            let start = token * mixer.embedding_dim;
            mixer.embeddings[start..start + mixer.embedding_dim].to_vec()
        })
        .collect::<Vec<_>>();
    let Some(media) = multimodal_input else {
        return text;
    };
    if media.tokens.is_empty() {
        return text;
    }
    let projected_media = media
        .tokens
        .iter()
        .map(|token| {
            let Some(projectors) = model.media_projectors.as_ref() else {
                return token
                    .embedding
                    .iter()
                    .map(|&value| tape.constant(f64::from(value)))
                    .collect::<Vec<_>>();
            };
            let matrix = projectors.matrix(token.modality);
            (0..projectors.embedding_dim)
                .map(|output| {
                    let mut sum = tape.constant(0.0);
                    for input in 0..projectors.embedding_dim {
                        let weight = matrix[output * projectors.embedding_dim + input];
                        let value = tape.constant(f64::from(token.embedding[input]));
                        let product = tape.mul(weight, value);
                        sum = tape.add(sum, product);
                    }
                    sum
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if matches!(
        mixer.mixer_kind,
        RunnableMixerKind::TanhRnn
            | RunnableMixerKind::GatedDeltaNet
            | RunnableMixerKind::StateMatrix
            | RunnableMixerKind::TttE2eHiddenState
            | RunnableMixerKind::Rosa
            | RunnableMixerKind::Titans
            | RunnableMixerKind::Rma
    ) {
        let mut inputs = projected_media;
        inputs.extend(text);
        return inputs;
    }
    let scale = LIV_MEDIA_SUMMARY_SCALE / projected_media.len() as f64;
    let mut summary = vec![tape.constant(0.0); mixer.embedding_dim];
    for embedding in &projected_media {
        for (dimension, value) in embedding.iter().copied().enumerate() {
            let scaled = tape.scale(value, scale);
            summary[dimension] = tape.add(summary[dimension], scaled);
        }
    }
    if text.is_empty() {
        return vec![summary];
    }
    text.into_iter()
        .map(|mut embedding| {
            for (value, condition) in embedding.iter_mut().zip(&summary) {
                *value = tape.add(*value, *condition);
            }
            embedding
        })
        .collect()
}

fn trace_stack(
    mixer: &TraceMixer,
    inputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let mut outputs = trace_layer_forward(&mixer.first_layer, inputs, tape);
    if mixer.first_layer.input_dim == mixer.first_layer.hidden_dim
        && !matches!(
            mixer.first_layer.mixer_kind,
            RunnableMixerKind::Rosa | RunnableMixerKind::Titans | RunnableMixerKind::Rma
        )
    {
        for (input, output) in inputs.iter().zip(&mut outputs) {
            for (input, output) in input.iter().zip(output) {
                *output = tape.add(*output, *input);
            }
        }
    }
    if mixer.sulora_stack_position == Some(1) {
        outputs = trace_sulora_sequence(mixer, &outputs, tape);
    }
    for (layer_index, layer) in mixer.additional_layers.iter().enumerate() {
        let layer_inputs = outputs;
        let mut next_outputs = trace_layer_forward(layer, &layer_inputs, tape);
        if layer.input_dim == layer.hidden_dim
            && !matches!(
                layer.mixer_kind,
                RunnableMixerKind::Rosa | RunnableMixerKind::Titans | RunnableMixerKind::Rma
            )
        {
            for (input, output) in layer_inputs.iter().zip(&mut next_outputs) {
                for (input, output) in input.iter().zip(output) {
                    *output = tape.add(*output, *input);
                }
            }
        }
        outputs = next_outputs;
        if mixer.sulora_stack_position == Some(layer_index + 2) {
            outputs = trace_sulora_sequence(mixer, &outputs, tape);
        }
    }
    outputs
}

fn trace_sulora_sequence(
    mixer: &TraceMixer,
    states: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<Vec<usize>> {
    let adapter = mixer
        .sulora_adapter
        .as_ref()
        .expect("validated in-stack SuLoRA adapter");
    let sequence_len = states.len();
    let mut mean_input = vec![tape.constant(0.0); adapter.input_width];
    for state in states {
        for (dimension, mean) in mean_input.iter_mut().enumerate() {
            let scaled = tape.scale(state[dimension], 1.0 / sequence_len as f64);
            *mean = tape.add(*mean, scaled);
        }
    }
    let mut logits = vec![tape.constant(0.0); adapter.expert_count];
    for (expert, logit) in logits.iter_mut().enumerate() {
        let start = expert * adapter.input_width;
        *logit = dot(
            tape,
            &adapter.router[start..start + adapter.input_width],
            &mean_input,
        );
    }
    let maximum = logits
        .iter()
        .map(|&logit| tape.value(logit))
        .fold(f64::NEG_INFINITY, f64::max);
    let maximum_node = tape.constant(maximum);
    let mut partition = tape.constant(0.0);
    for &logit in &logits {
        let centered = tape.sub(logit, maximum_node);
        let exponential = tape.exp(centered);
        partition = tape.add(partition, exponential);
    }
    let log_partition = tape.ln(partition);
    let probabilities = logits
        .iter()
        .map(|&logit| {
            let centered = tape.sub(logit, maximum_node);
            let normalized = tape.sub(centered, log_partition);
            tape.exp(normalized)
        })
        .collect::<Vec<_>>();
    let mut selected = (0..adapter.expert_count).collect::<Vec<_>>();
    selected.sort_by(|&left, &right| {
        tape.value(probabilities[right])
            .total_cmp(&tape.value(probabilities[left]))
            .then_with(|| left.cmp(&right))
    });
    selected.truncate(adapter.rank);
    states
        .iter()
        .map(|state| {
            let mut delta = vec![tape.constant(0.0); adapter.output_width];
            for (rank_index, &expert) in selected.iter().enumerate() {
                let basis_start = rank_index * adapter.input_width;
                let basis = adapter.input_basis[basis_start..basis_start + adapter.input_width]
                    .iter()
                    .map(|&value| tape.constant(f64::from(value)))
                    .collect::<Vec<_>>();
                let projection = dot(tape, &basis, state);
                let gated_projection = tape.mul(probabilities[expert], projection);
                let gated_projection = tape.scale(gated_projection, adapter.alpha as f64);
                let subspace_start = expert * adapter.output_width;
                for (output, delta_value) in delta.iter_mut().enumerate() {
                    let contribution =
                        tape.mul(adapter.subspaces[subspace_start + output], gated_projection);
                    *delta_value = tape.add(*delta_value, contribution);
                }
            }
            state
                .iter()
                .zip(delta)
                .map(|(&value, delta)| tape.add(value, delta))
                .collect()
        })
        .collect()
}

fn trace_readout_hidden(
    mixer: &TraceMixer,
    recurrent_outputs: &[Vec<usize>],
    tape: &mut ScalarTape,
) -> Vec<usize> {
    let mut outputs = recurrent_outputs.to_vec();
    for kind in &mixer.adapter_order {
        match kind {
            PostStackAdapterKind::SeededLegacy => {
                let adapter = mixer
                    .adapter
                    .as_ref()
                    .expect("validated legacy adapter order");
                let hidden = outputs.last().expect("recurrent sequence is non-empty");
                let mut features = vec![tape.constant(0.0); adapter.seed_count * adapter.rank];
                for branch in 0..adapter.seed_count {
                    for rank_index in 0..adapter.rank {
                        let index = branch * adapter.rank + rank_index;
                        let start = index * adapter.input_width;
                        features[index] = dot(
                            tape,
                            &adapter.input_factors[start..start + adapter.input_width],
                            hidden,
                        );
                    }
                }
                let scale = 1.0 / (adapter.rank * adapter.seed_count) as f64;
                let mut delta = vec![tape.constant(0.0); adapter.output_width];
                for branch in 0..adapter.seed_count {
                    for (output, delta_value) in delta.iter_mut().enumerate() {
                        let start = (branch * adapter.output_width + output) * adapter.rank;
                        for rank_index in 0..adapter.rank {
                            let factor = tape.mul(
                                adapter.output_factors[start + rank_index],
                                features[branch * adapter.rank + rank_index],
                            );
                            let factor = tape.scale(factor, scale);
                            *delta_value = tape.add(*delta_value, factor);
                        }
                    }
                }
                let output = hidden
                    .iter()
                    .zip(delta)
                    .map(|(&value, delta)| tape.add(value, delta))
                    .collect();
                *outputs.last_mut().unwrap() = output;
            }
            PostStackAdapterKind::Rosa => {
                let adapter = mixer
                    .rosa_adapter
                    .as_ref()
                    .expect("validated ROSA adapter order");
                let start = outputs.len().saturating_sub(ROSA_MAX_STEPS);
                let primal_inputs = outputs[start..]
                    .iter()
                    .map(|step| {
                        step.iter()
                            .map(|&value| tape.value(value) as f32)
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let rosa = crate::rosa::RosaInspiredAdapter {
                    embedding_zero: adapter
                        .embedding_zero
                        .iter()
                        .map(|&index| tape.value(index) as f32)
                        .collect(),
                    embedding_one: adapter
                        .embedding_one
                        .iter()
                        .map(|&index| tape.value(index) as f32)
                        .collect(),
                    input_gradient_tau_micros: adapter.input_gradient_tau_micros,
                };
                let (_, cache) = rosa
                    .forward(&primal_inputs)
                    .expect("validated bounded ROSA sequence");
                let final_indices = cache.indices.last().expect("ROSA sequence is non-empty");
                let output = outputs.last_mut().expect("recurrent sequence is non-empty");
                for (channel, index) in final_indices.iter().copied().enumerate() {
                    let residual = match index {
                        0 => adapter.embedding_zero[channel],
                        1 => adapter.embedding_one[channel],
                        _ => tape.constant(0.0),
                    };
                    output[channel] = tape.add(output[channel], residual);
                }
            }
            PostStackAdapterKind::MosLora => {
                let adapter = mixer
                    .moslora_adapter
                    .as_ref()
                    .expect("validated MoSLoRA adapter order");
                let hidden = outputs.last().expect("recurrent sequence is non-empty");
                let mut input_projection = vec![tape.constant(0.0); adapter.rank];
                for (rank_index, projected) in input_projection.iter_mut().enumerate() {
                    let start = rank_index * adapter.input_width;
                    *projected = dot(
                        tape,
                        &adapter.input_factors[start..start + adapter.input_width],
                        hidden,
                    );
                }
                let mut mixed_projection = vec![tape.constant(0.0); adapter.rank];
                for (row, mixed) in mixed_projection.iter_mut().enumerate() {
                    let start = row * adapter.rank;
                    *mixed = dot(
                        tape,
                        &adapter.mixer[start..start + adapter.rank],
                        &input_projection,
                    );
                }
                let scale = adapter.alpha as f64 / adapter.rank as f64;
                let mut delta = vec![tape.constant(0.0); adapter.output_width];
                for (output, value) in delta.iter_mut().enumerate() {
                    let start = output * adapter.rank;
                    let projected = dot(
                        tape,
                        &adapter.output_factors[start..start + adapter.rank],
                        &mixed_projection,
                    );
                    *value = tape.scale(projected, scale);
                }
                let output = hidden
                    .iter()
                    .zip(delta)
                    .map(|(&value, delta)| tape.add(value, delta))
                    .collect();
                *outputs.last_mut().unwrap() = output;
            }
            PostStackAdapterKind::SuLora => {
                if mixer.sulora_stack_position.is_none() {
                    outputs = trace_sulora_sequence(mixer, &outputs, tape);
                }
            }
        }
    }
    outputs.pop().expect("recurrent sequence is non-empty")
}

fn traced_loss(
    trace: &TraceModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    tape: &mut ScalarTape,
) -> usize {
    let inputs = trace_multimodal_embeddings(trace, example, multimodal_input, tape);
    let recurrent_outputs = trace_stack(&trace.mixer, &inputs, tape);
    let readout_hidden = trace_readout_hidden(&trace.mixer, &recurrent_outputs, tape);
    let normalization = 1.0 / (trace.mixer.hidden_dim as f64).sqrt();
    let row = example.context_bucket * trace.rank;
    let mut logits = trace.bias.clone();
    for basis in 0..trace.rank {
        let mut feature = tape.constant(0.0);
        for (unit, &activation) in readout_hidden.iter().enumerate() {
            let sign =
                crate::training::generated_trit(trace.seed ^ 0x524e_4e5f_5052_4f4a, unit, basis, 0)
                    as f64;
            if sign != 0.0 {
                let scaled = tape.scale(activation, sign * normalization);
                feature = tape.add(feature, scaled);
            }
        }
        for (output, logit) in logits.iter_mut().enumerate() {
            let readout_sign =
                crate::training::generated_trit(trace.seed, example.context_bucket, output, basis)
                    as f64;
            if readout_sign != 0.0 {
                let coefficient_feature = tape.mul(trace.coefficients[row + basis], feature);
                let contribution = tape.scale(coefficient_feature, readout_sign);
                *logit = tape.add(*logit, contribution);
            }
        }
    }
    let max_logit = logits
        .iter()
        .map(|&logit| tape.value(logit))
        .fold(f64::NEG_INFINITY, f64::max);
    let max_constant = tape.constant(max_logit);
    let mut partition = tape.constant(0.0);
    for &logit in &logits {
        let centered = tape.sub(logit, max_constant);
        let exponential = tape.exp(centered);
        partition = tape.add(partition, exponential);
    }
    let log_partition = tape.ln(partition);
    let centered_partition = tape.add(log_partition, max_constant);
    tape.sub(centered_partition, logits[example.target])
}

fn loss_gradient_and_hvp(
    model: &SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    parameters: &[f32],
    direction: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(parameters.len(), direction.len());
    let mut tape = ScalarTape::default();
    let parameter_nodes = parameters
        .iter()
        .zip(direction)
        .map(|(&parameter, &tangent)| tape.parameter(parameter, tangent))
        .collect::<Vec<_>>();
    let trace = trace_model(model, &parameter_nodes, multimodal_input, &mut tape);
    let loss = traced_loss(&trace, example, multimodal_input, &mut tape);
    let (gradient, hvp) = tape.backward(loss);
    let gradients = parameter_nodes
        .iter()
        .map(|&node| gradient[node] as f32)
        .collect();
    let hessian_vector_product = parameter_nodes
        .iter()
        .map(|&node| hvp[node] as f32)
        .collect();
    (gradients, hessian_vector_product)
}

/// Exact gradient of the recurrent next-character cross-entropy used by TTT.
pub(crate) fn recurrent_loss_gradient(
    model: &SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
) -> Vec<f32> {
    let parameters = crate::training::trainable_parameter_vector_for_media(model, multimodal_input);
    let (gradient, _) = loss_gradient_and_hvp(
        model,
        example,
        multimodal_input,
        &parameters,
        &vec![0.0; parameters.len()],
    );
    gradient
}

/// Exact gradient and Hessian-vector product for one support/query loss.
pub(crate) fn recurrent_loss_gradient_hvp(
    model: &SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    direction: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let parameters = crate::training::trainable_parameter_vector_for_media(model, multimodal_input);
    assert_eq!(parameters.len(), direction.len());
    loss_gradient_and_hvp(model, example, multimodal_input, &parameters, direction)
}

/// Apply one exact-gradient support update, clipped coordinatewise to the established bound.
pub(crate) fn apply_inner_update(
    model: &mut SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    learning_rate: f32,
) {
    let parameters = crate::training::trainable_parameter_vector_for_media(model, multimodal_input);
    let gradients = recurrent_loss_gradient(model, example, multimodal_input);
    let updated = parameters
        .iter()
        .zip(gradients)
        .map(|(&parameter, gradient)| {
            parameter - learning_rate * gradient.clamp(-INNER_GRADIENT_CLIP, INNER_GRADIENT_CLIP)
        })
        .collect::<Vec<_>>();
    let valid = crate::training::set_trainable_parameter_vector_for_media(
        model,
        &updated,
        multimodal_input,
    );
    debug_assert!(
        valid,
        "finite exact inner update must preserve parameter shape"
    );
}

/// Pull back a future meta-gradient through the coordinate-clipped inner update.
/// At |gradient| >= 5 the clamp derivative is defined as zero, including the boundary.
pub(crate) fn exact_clipped_inner_pullback(
    model: &SeededContextModel,
    example: &RecurrentExample,
    multimodal_input: Option<&ProjectedMultimodalInput>,
    future_gradient: &[f32],
) -> Vec<f32> {
    let raw_gradient = recurrent_loss_gradient(model, example, multimodal_input);
    let parameters = crate::training::trainable_parameter_vector_for_media(model, multimodal_input);
    let inner_rate_mask =
        crate::training::trainable_parameter_inner_rate_mask_for_media(model, multimodal_input);
    let direction = raw_gradient
        .iter()
        .zip(&parameters)
        .zip(future_gradient)
        .zip(inner_rate_mask)
        .map(|(((&gradient, &parameter), &future), is_inner_rate)| {
            let rate_update_is_interior = !is_inner_rate
                || (parameter
                    - INNER_LEARNING_RATE
                        * gradient.clamp(-INNER_GRADIENT_CLIP, INNER_GRADIENT_CLIP)
                    > crate::architecture::MIN_TTT_HIDDEN_STATE_RATE_MICROS as f32 / 1_000_000.0
                    && parameter
                        - INNER_LEARNING_RATE
                            * gradient.clamp(-INNER_GRADIENT_CLIP, INNER_GRADIENT_CLIP)
                        < crate::architecture::MAX_TTT_HIDDEN_STATE_RATE_MICROS as f32
                            / 1_000_000.0);
            if gradient.abs() < INNER_GRADIENT_CLIP && rate_update_is_interior {
                future
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let (_, hvp) = recurrent_loss_gradient_hvp(model, example, multimodal_input, &direction);
    hvp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_tape_gradient_and_hvp_match_centered_finite_difference_oracle() {
        let mut tape = ScalarTape::default();
        let x = tape.parameter(0.4, 0.7);
        let y = tape.parameter(-0.3, -0.2);
        let product = tape.mul(x, y);
        let nonlinear = tape.tanh(product);
        let square = tape.mul(x, x);
        let objective = tape.add(nonlinear, square);
        let (gradient, hvp) = tape.backward(objective);
        let eps = 1.0e-5;
        let objective_at =
            |x_value: f64, y_value: f64| (x_value * y_value).tanh() + x_value * x_value;
        let grad_x = (objective_at(0.4 + eps, -0.3) - objective_at(0.4 - eps, -0.3)) / (2.0 * eps);
        let gradient_x_at = |x_value: f64, y_value: f64| {
            let inner = (x_value * y_value).tanh();
            y_value * (1.0 - inner * inner) + 2.0 * x_value
        };
        let hvp_x = (gradient_x_at(0.4 + eps * 0.7, -0.3 - eps * 0.2)
            - gradient_x_at(0.4 - eps * 0.7, -0.3 + eps * 0.2))
            / (2.0 * eps);
        assert!((gradient[x] - grad_x).abs() < 1.0e-8);
        assert!((hvp[x] - hvp_x).abs() < 1.0e-7);
        assert!(gradient[y].is_finite());
        assert!(hvp[y].is_finite());
    }
}
