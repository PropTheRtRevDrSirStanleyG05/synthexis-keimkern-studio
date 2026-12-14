use serde::{Deserialize, Serialize};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct BenchmarkReport {
    pub input_width: usize,
    pub output_width: usize,
    pub generated_weight_count: usize,
    pub seed_payload_bytes: usize,
    pub packed_ternary_weight_bytes: usize,
    pub dense_f32_weight_bytes: usize,
    pub activation_payload_bytes: usize,
    pub procedural_elapsed: Duration,
    pub packed_ternary_elapsed: Duration,
    pub materialized_elapsed: Duration,
    pub maximum_output_difference: f32,
    pub maximum_packed_output_difference: f32,
}

#[derive(Debug, Clone)]
pub struct SeedTrainingReport {
    pub search_seed: u64,
    pub initial_best_loss: f32,
    pub final_loss: f32,
    pub final_accuracy_percent: f32,
    pub best_loss_by_generation: Vec<f32>,
    pub generations: usize,
    pub candidate_evaluations: usize,
    pub seed_count: usize,
    pub seed_payload_bytes: usize,
    pub expanded_weight_count: usize,
    pub best_seeds: [u64; 3],
}

/// Small-integer weight generation schemes driven by a deterministic PRNG.
///
/// Every scheme reconstructs the same weight for the same `(seed, index)` input,
/// so a compact `(seed, shape, scheme)` recipe is enough to reproduce the full
/// logical tensor without storing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightScheme {
    /// Balanced ternary values in {-1, 0, +1}. Five values pack into one byte (base-3).
    BalancedTernary,
    /// Bipolar values in {-1, +1}. Eight values pack into one byte (1 bit each).
    Bipolar,
    /// Balanced quinary values in {-2, -1, 0, +1, +2}. Three values pack into one byte (base-5).
    Quinary,
}

impl WeightScheme {
    pub const ALL: [Self; 3] = [Self::BalancedTernary, Self::Bipolar, Self::Quinary];

    pub fn label(self) -> &'static str {
        match self {
            Self::BalancedTernary => "balanced ternary {-1,0,+1}",
            Self::Bipolar => "bipolar {-1,+1}",
            Self::Quinary => "balanced quinary {-2,-1,0,+1,+2}",
        }
    }

    /// How many logical weights are encoded per packed byte.
    pub fn values_per_packed_byte(self) -> usize {
        match self {
            Self::BalancedTernary => 5,
            Self::Bipolar => 8,
            Self::Quinary => 3,
        }
    }

    /// Nominal bits per weight for the simple packed codec used by this module.
    pub fn packed_bits_per_weight(self) -> f32 {
        8.0 / self.values_per_packed_byte() as f32
    }

    /// Map an already-mixed hash value to a scheme weight.
    ///
    /// Use this when the caller owns the key-mixing strategy (for example, a
    /// multi-dimensional readout index that mixes several coordinates into one key
    /// before calling `mix64`). For standard 1D tensor reconstruction, prefer
    /// [`Self::generate`].
    #[inline]
    pub fn decode_mixed(self, mixed: u64) -> i8 {
        match self {
            Self::BalancedTernary => (mixed % 3) as i8 - 1,
            Self::Bipolar => {
                if mixed & 1 == 0 {
                    -1
                } else {
                    1
                }
            }
            Self::Quinary => (mixed % 5) as i8 - 2,
        }
    }

    /// Deterministic PRNG-driven weight generation for one logical tensor index.
    #[inline]
    pub fn generate(self, seed: u64, index: usize) -> i8 {
        let mixed = mix64(seed ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.decode_mixed(mixed)
    }

    fn encode_offset(self, value: i8) -> u8 {
        match self {
            Self::BalancedTernary => {
                debug_assert!((-1..=1).contains(&value));
                (value + 1) as u8
            }
            Self::Bipolar => {
                debug_assert!(value == -1 || value == 1);
                u8::from(value == 1)
            }
            Self::Quinary => {
                debug_assert!((-2..=2).contains(&value));
                (value + 2) as u8
            }
        }
    }

    fn decode_offset(self, encoded: u8) -> Result<i8, String> {
        match self {
            Self::BalancedTernary => {
                if encoded > 2 {
                    return Err("Balanced-ternary digit is outside the valid range.".to_string());
                }
                Ok(encoded as i8 - 1)
            }
            Self::Bipolar => {
                if encoded > 1 {
                    return Err("Bipolar digit is outside the valid range.".to_string());
                }
                Ok(if encoded == 0 { -1 } else { 1 })
            }
            Self::Quinary => {
                if encoded > 4 {
                    return Err("Quinary digit is outside the valid range.".to_string());
                }
                Ok(encoded as i8 - 2)
            }
        }
    }

    fn radix(self) -> u16 {
        match self {
            Self::BalancedTernary => 3,
            Self::Bipolar => 2,
            Self::Quinary => 5,
        }
    }
}

/// Describes the procedurally generated readout tensor used by the live model.
///
/// The readout is a ternary tensor keyed by `(context_bucket, output, basis)`.
/// Each value is reconstructed from the model seed with the same `mix64` +
/// balanced-ternary decode rule used by `training::generated_trit`. This makes
/// the readout's seed-based weight reconstruction explicit as a compact recipe:
/// 8 bytes of seed payload describe the full logical tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadoutTensorRecipe {
    pub seed: u64,
    pub context_buckets: usize,
    pub vocabulary_size: usize,
    pub rank: usize,
}

impl ReadoutTensorRecipe {
    pub fn new(seed: u64, context_buckets: usize, vocabulary_size: usize, rank: usize) -> Self {
        Self {
            seed,
            context_buckets,
            vocabulary_size,
            rank,
        }
    }

    pub fn weight_count(&self) -> usize {
        self.context_buckets
            .saturating_mul(self.vocabulary_size)
            .saturating_mul(self.rank)
    }

    /// Width of one context-bucket row when the readout is viewed as a 2D
    /// tensor of shape `(context_buckets, vocabulary_size * rank)`.
    ///
    /// Within a row, entries are ordered `(output, basis)`, matching the
    /// canonical flat index `(context_bucket * vocabulary_size + output) * rank + basis`.
    pub fn output_width(&self) -> usize {
        self.vocabulary_size.saturating_mul(self.rank)
    }

    pub fn seed_payload_bytes(&self) -> usize {
        std::mem::size_of::<u64>()
    }

    pub fn dense_f32_equivalent_bytes(&self) -> usize {
        self.weight_count()
            .saturating_mul(std::mem::size_of::<f32>())
    }

    pub fn packed_ternary_bytes(&self) -> usize {
        packed_len(self.weight_count(), WeightScheme::BalancedTernary)
    }

    /// Canonical flat index for `(context_bucket, output, basis)`.
    /// Layout is row-major as `(context_bucket * vocabulary_size + output) * rank + basis`.
    #[inline]
    pub fn flat_index(&self, context_bucket: usize, output: usize, basis: usize) -> usize {
        debug_assert!(context_bucket < self.context_buckets);
        debug_assert!(output < self.vocabulary_size);
        debug_assert!(basis < self.rank);
        context_bucket
            .saturating_mul(self.vocabulary_size)
            .saturating_add(output)
            .saturating_mul(self.rank)
            .saturating_add(basis)
    }

    #[inline]
    pub fn coords_from_flat_index(&self, index: usize) -> (usize, usize, usize) {
        let basis = index % self.rank.max(1);
        let row = index / self.rank.max(1);
        let output = row % self.vocabulary_size.max(1);
        let context_bucket = row / self.vocabulary_size.max(1);
        (context_bucket, output, basis)
    }

    /// Reconstruct one readout weight using the same key formula as the training path.
    #[inline]
    pub fn weight_at(&self, context_bucket: usize, output: usize, basis: usize) -> i8 {
        debug_assert!(context_bucket < self.context_buckets);
        debug_assert!(output < self.vocabulary_size);
        debug_assert!(basis < self.rank);
        let key = self.seed
            ^ (context_bucket as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (output as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (basis as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        WeightScheme::BalancedTernary.decode_mixed(mix64(key))
    }

    #[inline]
    pub fn weight_at_flat_index(&self, index: usize) -> i8 {
        let (context_bucket, output, basis) = self.coords_from_flat_index(index);
        self.weight_at(context_bucket, output, basis)
    }

    /// Pack the full readout tensor into the 5-trits-per-byte ternary codec.
    /// Order is canonical flat index `(context, output, basis)`.
    pub fn pack_ternary(&self) -> Vec<u8> {
        pack_readout_ternary(*self)
    }

    /// Materialize a contiguous block of context-bucket rows as f32 values.
    ///
    /// Rows are context buckets (`row_start..row_start + row_count`, clamped to
    /// `context_buckets`, like the other recipes' row-block materializers), and
    /// each row is `output_width() == vocabulary_size * rank` wide with entries
    /// ordered `(output, basis)`. This is the compute-for-memory knob for the
    /// readout: only `row_count * output_width()` f32 values are resident.
    pub fn materialize_row_block(&self, row_start: usize, row_count: usize) -> Vec<f32> {
        let row_end = row_start
            .saturating_add(row_count)
            .min(self.context_buckets);
        let actual_rows = row_end.saturating_sub(row_start);
        let mut block = Vec::with_capacity(actual_rows.saturating_mul(self.output_width()));
        for context_bucket in row_start..row_end {
            for output in 0..self.vocabulary_size {
                for basis in 0..self.rank {
                    block.push(self.weight_at(context_bucket, output, basis) as f32);
                }
            }
        }
        block
    }

    /// Alias matching the other recipes' `materialize_row_block_f32` naming.
    pub fn materialize_row_block_f32(&self, row_start: usize, row_count: usize) -> Vec<f32> {
        self.materialize_row_block(row_start, row_count)
    }
}

/// Procedural tensor with deterministic per-block scaling (and optional affine offset).
///
/// Base weights come from a `WeightScheme`; each block gets PRNG-derived scale (and
/// optionally offset) from the same seed. Stored payload stays 8 bytes (seed only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockScaledRecipe {
    pub input_width: usize,
    pub output_width: usize,
    pub seed: u64,
    pub base: WeightScheme,
    pub block_len: usize,
    pub affine: bool,
}

impl BlockScaledRecipe {
    pub fn new(
        input_width: usize,
        output_width: usize,
        seed: u64,
        base: WeightScheme,
        block_len: usize,
    ) -> Self {
        Self {
            input_width,
            output_width,
            seed,
            base,
            block_len: block_len.max(1),
            affine: false,
        }
    }

    /// Like `new`, but also applies a deterministic per-block PRNG-derived offset.
    pub fn new_affine(
        input_width: usize,
        output_width: usize,
        seed: u64,
        base: WeightScheme,
        block_len: usize,
    ) -> Self {
        Self {
            input_width,
            output_width,
            seed,
            base,
            block_len: block_len.max(1),
            affine: true,
        }
    }

    pub fn seed_payload_bytes(&self) -> usize {
        std::mem::size_of::<u64>()
    }

    pub fn weight_count(&self) -> usize {
        self.input_width.saturating_mul(self.output_width)
    }

    pub fn dense_f32_weight_bytes(&self) -> usize {
        self.weight_count()
            .saturating_mul(std::mem::size_of::<f32>())
    }

    #[inline]
    fn block_scale(&self, block_index: usize) -> f32 {
        let mixed = mix64(self.seed ^ 0x5343_414C_4500_0000 ^ block_index as u64);
        // 7 deterministic levels: 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75
        let level = (mixed % 7) as f32;
        0.25 + level * 0.25
    }

    #[inline]
    fn block_offset(&self, block_index: usize) -> f32 {
        let mixed = mix64(self.seed ^ 0x4F46_4653_4554_0000 ^ block_index as u64);
        // 9 deterministic levels: -0.5 .. 0.5 in 0.125 steps
        let level = (mixed % 9) as i32 - 4;
        level as f32 * 0.125
    }

    #[inline]
    pub fn weight_at_index_f32(&self, index: usize) -> f32 {
        let base = self.base.generate(self.seed, index) as f32;
        let block_index = index / self.block_len.max(1);
        let scaled = base * self.block_scale(block_index);
        if self.affine {
            scaled + self.block_offset(block_index)
        } else {
            scaled
        }
    }

    pub fn materialize_f32(&self) -> Vec<f32> {
        (0..self.weight_count())
            .map(|index| self.weight_at_index_f32(index))
            .collect()
    }

    pub fn materialize_row_block_f32(&self, row_start: usize, row_count: usize) -> Vec<f32> {
        let row_end = row_start.saturating_add(row_count).min(self.input_width);
        let mut block = Vec::with_capacity(
            row_end
                .saturating_sub(row_start)
                .saturating_mul(self.output_width),
        );
        for row in row_start..row_end {
            let start = row * self.output_width;
            for col in 0..self.output_width {
                block.push(self.weight_at_index_f32(start + col));
            }
        }
        block
    }

    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let mut output = vec![0.0_f32; self.output_width];
        for (row, input_value) in input.iter().copied().enumerate() {
            let row_offset = row * self.output_width;
            for (col, output_value) in output.iter_mut().enumerate() {
                *output_value += input_value * self.weight_at_index_f32(row_offset + col);
            }
        }
        Ok(output)
    }

    pub fn forward_row_blocked(&self, input: &[f32], row_block: usize) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let row_block = row_block.max(1);
        let mut output = vec![0.0_f32; self.output_width];
        let mut row_start = 0usize;
        while row_start < self.input_width {
            let row_end = row_start.saturating_add(row_block).min(self.input_width);
            let block = self.materialize_row_block_f32(row_start, row_end - row_start);
            for (block_row, row) in (row_start..row_end).enumerate() {
                let input_value = input[row];
                let block_offset = block_row * self.output_width;
                for col in 0..self.output_width {
                    output[col] += input_value * block[block_offset + col];
                }
            }
            row_start = row_end;
        }
        Ok(output)
    }
}

/// Coordinate feature set for the hypernetwork generator.
/// Selectable/manifest-described; keeps the seed as the only weight payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HypernetworkCoordinateFeatures {
    /// (row_norm, col_norm, 1.0) - legacy/default.
    #[default]
    RowColBias,
    /// (row_norm, col_norm, row_norm*col_norm, 1.0) - adds an interaction term.
    RowColBiasProduct,
}

impl HypernetworkCoordinateFeatures {
    pub fn input_dim(self) -> usize {
        match self {
            Self::RowColBias => 3,
            Self::RowColBiasProduct => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RowColBias => "row,col,bias",
            Self::RowColBiasProduct => "row,col,row*col,bias",
        }
    }
}

/// A tiny deterministic coordinate-conditioned hypernetwork.
///
/// Stores only an 8-byte seed (+ shape metadata). Generator parameters are derived
/// from the seed via PRNG, then the generator maps normalized coordinates to a
/// weight value. This is a bounded CPPN-style hypernetwork demo: small generator,
/// larger reconstructed tensor. It is not a trained meta-learning system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HypernetworkRecipe {
    pub input_width: usize,
    pub output_width: usize,
    pub seed: u64,
    pub hidden_width: usize,
    /// Selectable coordinate features (manifest-described). Defaults to RowColBias.
    #[serde(default)]
    pub features: HypernetworkCoordinateFeatures,
}

impl HypernetworkRecipe {
    pub fn new(input_width: usize, output_width: usize, seed: u64, hidden_width: usize) -> Self {
        Self {
            input_width,
            output_width,
            seed,
            hidden_width: hidden_width.max(1),
            features: HypernetworkCoordinateFeatures::RowColBias,
        }
    }

    pub fn with_features(
        input_width: usize,
        output_width: usize,
        seed: u64,
        hidden_width: usize,
        features: HypernetworkCoordinateFeatures,
    ) -> Self {
        Self {
            input_width,
            output_width,
            seed,
            hidden_width: hidden_width.max(1),
            features,
        }
    }

    pub fn seed_payload_bytes(&self) -> usize {
        std::mem::size_of::<u64>()
    }

    pub fn generator_parameter_count(&self) -> usize {
        // W1(hidden,d) + b1(hidden) + W2(hidden) + b2(1)
        let d = self.features.input_dim();
        self.hidden_width
            .saturating_mul(d.saturating_add(2))
            .saturating_add(1)
    }

    pub fn dense_f32_weight_bytes(&self) -> usize {
        self.input_width
            .saturating_mul(self.output_width)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    pub fn weight_count(&self) -> usize {
        self.input_width.saturating_mul(self.output_width)
    }

    #[inline]
    fn generator_param(&self, index: usize) -> f32 {
        ((mix64(self.seed ^ 0x4859_5045_5230_0000 ^ index as u64) % 2001) as f32 / 1000.0 - 1.0)
            * 0.5
    }

    /// Generate one target weight from normalized coordinates via the seed-derived generator.
    pub fn weight_at(&self, row: usize, col: usize) -> f32 {
        let mut hidden = vec![0.0_f32; self.hidden_width];
        self.weight_at_buf(row, col, &mut hidden)
    }

    fn weight_at_buf(&self, row: usize, col: usize, hidden: &mut [f32]) -> f32 {
        debug_assert!(row < self.input_width);
        debug_assert!(col < self.output_width);
        debug_assert!(hidden.len() == self.hidden_width);
        let x_row = if self.input_width <= 1 {
            0.0
        } else {
            (row as f32 / (self.input_width - 1) as f32) * 2.0 - 1.0
        };
        let x_col = if self.output_width <= 1 {
            0.0
        } else {
            (col as f32 / (self.output_width - 1) as f32) * 2.0 - 1.0
        };
        // Fixed-max feature buffer to avoid allocation.
        let mut inputs = [0.0_f32; 4];
        let d = match self.features {
            HypernetworkCoordinateFeatures::RowColBias => {
                inputs[0] = x_row;
                inputs[1] = x_col;
                inputs[2] = 1.0;
                3usize
            }
            HypernetworkCoordinateFeatures::RowColBiasProduct => {
                inputs[0] = x_row;
                inputs[1] = x_col;
                inputs[2] = x_row * x_col;
                inputs[3] = 1.0;
                4usize
            }
        };
        let hidden_width = self.hidden_width;
        let b1_offset = hidden_width * d;
        let w2_offset = b1_offset + hidden_width;
        let b2_offset = w2_offset + hidden_width;
        for (h, hidden_value) in hidden.iter_mut().enumerate() {
            let mut sum = self.generator_param(b1_offset + h); // b1
            for (i, input_value) in inputs.iter().take(d).copied().enumerate() {
                sum += input_value * self.generator_param(h * d + i); // W1
            }
            *hidden_value = sum.tanh();
        }
        let mut out = self.generator_param(b2_offset); // b2
        for (h, hidden_value) in hidden.iter().copied().enumerate() {
            out += hidden_value * self.generator_param(w2_offset + h); // W2
        }
        out.tanh()
    }

    pub fn materialize_f32(&self) -> Vec<f32> {
        let mut weights = Vec::with_capacity(self.weight_count());
        let mut hidden = vec![0.0_f32; self.hidden_width];
        for row in 0..self.input_width {
            for col in 0..self.output_width {
                weights.push(self.weight_at_buf(row, col, &mut hidden));
            }
        }
        weights
    }

    /// Matrix-vector multiply by generating weights on the fly (no dense matrix stored).
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let mut output = vec![0.0_f32; self.output_width];
        let mut hidden = vec![0.0_f32; self.hidden_width];
        for (row, input_value) in input.iter().copied().enumerate() {
            for (col, output_value) in output.iter_mut().enumerate() {
                *output_value += input_value * self.weight_at_buf(row, col, &mut hidden);
            }
        }
        Ok(output)
    }

    /// Materialize only a contiguous row block `row_start..row_end` (end exclusive).
    pub fn materialize_row_block_f32(&self, row_start: usize, row_count: usize) -> Vec<f32> {
        let row_end = row_start.saturating_add(row_count).min(self.input_width);
        let actual_rows = row_end.saturating_sub(row_start);
        let mut block = Vec::with_capacity(actual_rows.saturating_mul(self.output_width));
        let mut hidden = vec![0.0_f32; self.hidden_width];
        for row in row_start..row_end {
            for col in 0..self.output_width {
                block.push(self.weight_at_buf(row, col, &mut hidden));
            }
        }
        block
    }

    /// Matrix-vector multiply with bounded transient weight memory.
    pub fn forward_row_blocked(&self, input: &[f32], row_block: usize) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let row_block = row_block.max(1);
        let mut output = vec![0.0_f32; self.output_width];
        let mut row_start = 0usize;
        while row_start < self.input_width {
            let row_end = row_start.saturating_add(row_block).min(self.input_width);
            let block = self.materialize_row_block_f32(row_start, row_end - row_start);
            for (block_row, row) in (row_start..row_end).enumerate() {
                let input_value = input[row];
                let block_offset = block_row * self.output_width;
                for column in 0..self.output_width {
                    output[column] += input_value * block[block_offset + column];
                }
            }
            row_start = row_end;
        }
        Ok(output)
    }
}

/// Salt used by the live model for the hidden-to-readout-basis projection tensor.
/// The projection is reconstructed as `generated_trit(model.seed ^ salt, unit, basis, 0)`.
pub const RNN_PROJECTION_SEED_SALT: u64 = 0x524e_4e5f_5052_4f4a;

/// Salt for seeded tanh-RNN input projection base weights.
pub const TANH_RNN_INPUT_GENERATOR_SALT: u64 = 0x494e_5055_545f_5747;
/// Salt for seeded tanh-RNN recurrent projection base weights.
pub const TANH_RNN_RECURRENT_GENERATOR_SALT: u64 = 0x5245_4355_525f_5747;

/// Deterministic continuous weight for seeded tanh-RNN base matrices.
///
/// This is the shared PRNG-driven generator used by compact tanh-RNN projections:
/// `((mix64(seed ^ salt ^ index) % 2001) / 1000 - 1) * 0.08`, producing values in
/// `[-0.08, 0.08]` in `0.00008` increments.
#[inline]
pub fn seeded_tanh_rnn_base_weight(seed: u64, index: usize, salt: u64) -> f32 {
    ((mix64(seed ^ salt ^ index as u64) % 2001) as f32 / 1000.0 - 1.0) * 0.08
}

/// How a procedural tensor is keyed/reconstructed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProceduralTensorKind {
    /// 2D tensor reconstructed from a 1D PRNG index (`row * output_width + column`).
    Linear(ProceduralTensorRecipe),
    /// Readout-shaped tensor reconstructed from a 4D key
    /// `(seed, context_or_unit, output_or_basis, basis_or_zero)` via mix64 + balanced ternary.
    Readout(ReadoutTensorRecipe),
    /// Continuous tanh-RNN base matrix reconstructed from `(seed, index, salt)`.
    /// Stored as learned residual factors in compact mode; the base itself is seed-only.
    SeededTanhRnnBase {
        seed: u64,
        salt: u64,
        rows: usize,
        cols: usize,
        /// Bytes of seed payload attributed to this entry. Use 0 when the seed is
        /// already counted by another entry that shares the same stored seed.
        stored_seed_bytes: usize,
    },
    /// Coordinate-conditioned hypernetwork (seed-derived tiny generator -> target weights).
    Hypernetwork(HypernetworkRecipe),
    /// Integer base scheme with deterministic per-block PRNG-derived scaling.
    BlockScaled(BlockScaledRecipe),
}

impl ProceduralTensorKind {
    /// Reconstruction shape as (row_count, row_width) for row-block planning.
    ///
    /// - Linear/BlockScaled/Hypernetwork: (input_width, output_width)
    /// - Readout: (context_buckets, vocabulary_size * rank) — matches `materialize_row_block`
    /// - SeededTanhRnnBase: (rows, cols)
    pub fn reconstruction_shape(&self) -> (usize, usize) {
        match self {
            Self::Linear(recipe) => (recipe.input_width, recipe.output_width),
            Self::Readout(recipe) => (
                recipe.context_buckets,
                recipe.vocabulary_size.saturating_mul(recipe.rank),
            ),
            Self::SeededTanhRnnBase { rows, cols, .. } => (*rows, *cols),
            Self::Hypernetwork(recipe) => (recipe.input_width, recipe.output_width),
            Self::BlockScaled(recipe) => (recipe.input_width, recipe.output_width),
        }
    }

    /// Row-block reconstruction plan for a transient byte budget.
    pub fn plan_for_budget(&self, budget_bytes: usize) -> ReconstructionPlan {
        let (rows, row_width) = self.reconstruction_shape();
        ReconstructionPlan::for_shape(
            rows,
            row_width,
            self.seed_payload_bytes(),
            self.packed_bytes(),
            self.dense_f32_equivalent_bytes(),
            budget_bytes,
        )
    }

    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Linear(_) => "linear_prng",
            Self::Readout(_) => "readout_ternary_4d",
            Self::SeededTanhRnnBase { .. } => "seeded_tanh_rnn_base",
            Self::Hypernetwork(_) => "hypernetwork_coord_mlp",
            Self::BlockScaled(_) => "block_scaled_prng",
        }
    }

    /// Materialize a row block as f32 values.
    /// Row/width semantics match `reconstruction_shape()`.
    pub fn materialize_row_block_f32(&self, row_start: usize, row_count: usize) -> Vec<f32> {
        match self {
            Self::Linear(recipe) => recipe.materialize_row_block_f32(row_start, row_count),
            Self::Readout(recipe) => recipe.materialize_row_block(row_start, row_count),
            Self::BlockScaled(recipe) => recipe.materialize_row_block_f32(row_start, row_count),
            Self::Hypernetwork(recipe) => recipe.materialize_row_block_f32(row_start, row_count),
            Self::SeededTanhRnnBase {
                seed,
                salt,
                rows,
                cols,
                ..
            } => {
                let row_end = row_start.saturating_add(row_count).min(*rows);
                let mut block =
                    Vec::with_capacity(row_end.saturating_sub(row_start).saturating_mul(*cols));
                for row in row_start..row_end {
                    let base = row.saturating_mul(*cols);
                    for col in 0..*cols {
                        block.push(seeded_tanh_rnn_base_weight(*seed, base + col, *salt));
                    }
                }
                block
            }
        }
    }

    pub fn seed_payload_bytes(&self) -> usize {
        match self {
            Self::Linear(recipe) => recipe.seed_payload_bytes(),
            Self::Readout(recipe) => recipe.seed_payload_bytes(),
            Self::SeededTanhRnnBase {
                stored_seed_bytes, ..
            } => *stored_seed_bytes,
            Self::Hypernetwork(recipe) => recipe.seed_payload_bytes(),
            Self::BlockScaled(recipe) => recipe.seed_payload_bytes(),
        }
    }

    pub fn logical_weight_count(&self) -> usize {
        match self {
            Self::Linear(recipe) => recipe.weight_count(),
            Self::Readout(recipe) => recipe.weight_count(),
            Self::SeededTanhRnnBase { rows, cols, .. } => rows.saturating_mul(*cols),
            Self::Hypernetwork(recipe) => recipe.weight_count(),
            Self::BlockScaled(recipe) => recipe.weight_count(),
        }
    }

    pub fn dense_f32_equivalent_bytes(&self) -> usize {
        match self {
            Self::Linear(recipe) => recipe.dense_f32_weight_bytes(),
            Self::Readout(recipe) => recipe.dense_f32_equivalent_bytes(),
            Self::SeededTanhRnnBase { rows, cols, .. } => rows
                .saturating_mul(*cols)
                .saturating_mul(std::mem::size_of::<f32>()),
            Self::Hypernetwork(recipe) => recipe.dense_f32_weight_bytes(),
            Self::BlockScaled(recipe) => recipe.dense_f32_weight_bytes(),
        }
    }

    /// Packed bytes when a compact integer codec applies; for continuous/hypernetwork
    /// or block-scaled float generators with no packed codec, this reports the dense f32 equivalent.
    pub fn packed_bytes(&self) -> usize {
        match self {
            Self::Linear(recipe) => recipe.packed_weight_bytes(),
            Self::Readout(recipe) => recipe.packed_ternary_bytes(),
            Self::SeededTanhRnnBase { .. } => self.dense_f32_equivalent_bytes(),
            Self::Hypernetwork(recipe) => recipe.dense_f32_weight_bytes(),
            Self::BlockScaled(recipe) => recipe.dense_f32_weight_bytes(),
        }
    }

    /// Reconstruct a base weight for `SeededTanhRnnBase` (row-major index).
    /// Returns `None` for non-continuous-base kinds.
    pub fn seeded_tanh_rnn_base_weight_at(&self, index: usize) -> Option<f32> {
        match self {
            Self::SeededTanhRnnBase {
                seed,
                salt,
                rows,
                cols,
                ..
            } => {
                debug_assert!(index < rows.saturating_mul(*cols));
                Some(seeded_tanh_rnn_base_weight(*seed, index, *salt))
            }
            _ => None,
        }
    }
}

/// One named procedural tensor in a reconstruction manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProceduralManifestEntry {
    pub name: String,
    pub kind: ProceduralTensorKind,
    /// Stored seed bytes attributed to this entry. May be 0 when the entry
    /// shares a seed already counted by another entry.
    pub stored_seed_bytes: usize,
}

impl ProceduralManifestEntry {
    pub fn new(
        name: impl Into<String>,
        kind: ProceduralTensorKind,
        stored_seed_bytes: usize,
    ) -> Self {
        Self {
            name: name.into(),
            kind,
            stored_seed_bytes,
        }
    }
}

/// Versioned manifest describing which tensors can be reconstructed from seeds.
///
/// This is a reconstruction/planning descriptor, not a checkpoint format. It makes
/// the "store seeds, reconstruct weights on demand" contract explicit and auditable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProceduralReconstructionManifest {
    pub schema_version: u16,
    pub entries: Vec<ProceduralManifestEntry>,
}

/// Budgeted row-block plan for one manifest entry (compute-for-memory planning).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBudgetPlanEntry {
    pub name: String,
    #[serde(default)]
    pub kind: String,
    pub row_count: usize,
    pub row_width: usize,
    pub row_block: usize,
    pub pass_count: usize,
    pub transient_buffer_bytes: usize,
    pub seed_payload_bytes: usize,
    pub dense_f32_equivalent_bytes: usize,
}

/// Compact aggregate summary of a procedural manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSummary {
    pub schema_version: u16,
    pub entry_count: usize,
    pub total_seed_payload_bytes: usize,
    pub total_logical_weight_count: usize,
    pub total_packed_bytes: usize,
    pub total_dense_f32_equivalent_bytes: usize,
}

/// Per-entry row-block plans for a transient-memory budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBudgetPlan {
    pub budget_bytes: usize,
    pub entries: Vec<ManifestBudgetPlanEntry>,
}

impl ManifestBudgetPlan {
    pub fn total_transient_buffer_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.transient_buffer_bytes)
            .fold(0usize, usize::saturating_add)
    }

    pub fn max_transient_buffer_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.transient_buffer_bytes)
            .max()
            .unwrap_or(0)
    }
}

/// Serializable "seed genome" snapshot: manifest + optional compute-for-memory budget plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProceduralGenomeSnapshot {
    pub manifest: ProceduralReconstructionManifest,
    pub budget_plan: Option<ManifestBudgetPlan>,
}

impl ProceduralGenomeSnapshot {
    pub fn new(
        manifest: ProceduralReconstructionManifest,
        budget_bytes: Option<usize>,
    ) -> Result<Self, String> {
        let manifest = manifest.migrate_to_current()?;
        let budget_plan = budget_bytes.map(|budget| manifest.plan_for_budget(budget));
        Ok(Self {
            manifest,
            budget_plan,
        })
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self)
            .map_err(|error| format!("Could not serialize procedural genome snapshot: {error}"))
    }

    pub fn from_json_compatible(json: &str) -> Result<Self, String> {
        let mut snapshot: Self = serde_json::from_str(json)
            .map_err(|error| format!("Invalid procedural genome snapshot JSON: {error}"))?;
        snapshot.manifest = snapshot.manifest.migrate_to_current()?;
        if let Some(plan) = &snapshot.budget_plan {
            // Recompute plan shape/bytes from manifest for consistency with current logic.
            let recomputed = snapshot.manifest.plan_for_budget(plan.budget_bytes);
            snapshot.budget_plan = Some(recomputed);
        }
        Ok(snapshot)
    }
}

impl ProceduralReconstructionManifest {
    pub const SCHEMA_VERSION: u16 = 1;

    pub fn new(entries: Vec<ProceduralManifestEntry>) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            entries,
        }
    }

    pub fn is_supported_schema_version(version: u16) -> bool {
        version == Self::SCHEMA_VERSION
    }

    /// Validate schema version and seed-accounting invariants.
    pub fn validate(&self) -> Result<(), String> {
        if !Self::is_supported_schema_version(self.schema_version) {
            return Err(format!(
                "Unsupported procedural manifest schema version {} (expected {})",
                self.schema_version,
                Self::SCHEMA_VERSION
            ));
        }
        for entry in &self.entries {
            if entry.stored_seed_bytes > entry.kind.seed_payload_bytes() {
                return Err(format!(
                    "Manifest entry '{}' stores {} seed bytes but kind reports {}",
                    entry.name,
                    entry.stored_seed_bytes,
                    entry.kind.seed_payload_bytes()
                ));
            }
        }
        let counted = self
            .entries
            .iter()
            .map(|entry| entry.stored_seed_bytes)
            .fold(0usize, usize::saturating_add);
        if counted != self.total_seed_payload_bytes() {
            return Err("Manifest seed-byte total does not match entries".to_string());
        }
        Ok(())
    }

    /// Migrate a deserialized manifest to the current schema version, then validate.
    ///
    /// This is the explicit compatibility boundary for persisted/transported manifests.
    /// v1 is the only supported schema today; future schema bumps add stepwise migrations here.
    pub fn migrate_to_current(self) -> Result<Self, String> {
        match self.schema_version {
            v if v == Self::SCHEMA_VERSION => {
                // Current schema: nothing to migrate.
            }
            v if v < Self::SCHEMA_VERSION => {
                // No older schemas exist yet. Keep the hook explicit for future migrations.
                return Err(format!(
                    "Unsupported procedural manifest schema version {} (older than current {})",
                    v,
                    Self::SCHEMA_VERSION
                ));
            }
            v => {
                return Err(format!(
                    "Unsupported procedural manifest schema version {} (newer than supported {})",
                    v,
                    Self::SCHEMA_VERSION
                ));
            }
        }
        self.validate()?;
        Ok(self)
    }

    /// Deserialize JSON and apply schema migration + validation.
    pub fn from_json_compatible(json: &str) -> Result<Self, String> {
        let manifest: Self = serde_json::from_str(json)
            .map_err(|error| format!("Invalid procedural manifest JSON: {error}"))?;
        manifest.migrate_to_current()
    }

    /// Serialize to JSON (current schema).
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self)
            .map_err(|error| format!("Could not serialize procedural manifest: {error}"))
    }

    /// Manifest for the current live model's procedural readout tensors.
    ///
    /// Covers the balanced-ternary tensors reconstructed via `generated_trit`:
    /// - the readout basis tensor `(context_buckets, vocabulary_size, rank)` (always present)
    /// - the hidden-to-basis projection `(hidden_dim, rank, 1)` when `hidden_dim > 0`
    ///   (uses the RNN projection salt)
    pub fn for_readout_model(
        seed: u64,
        context_buckets: usize,
        vocabulary_size: usize,
        rank: usize,
        hidden_dim: usize,
    ) -> Self {
        let mut entries = vec![ProceduralManifestEntry::new(
            "readout_basis",
            ProceduralTensorKind::Readout(ReadoutTensorRecipe::new(
                seed,
                context_buckets,
                vocabulary_size,
                rank,
            )),
            std::mem::size_of::<u64>(),
        )];
        if hidden_dim > 0 {
            // The projection uses the same stored model seed XORed with a code constant salt.
            entries.push(ProceduralManifestEntry::new(
                "hidden_to_basis_projection",
                ProceduralTensorKind::Readout(ReadoutTensorRecipe::new(
                    seed ^ RNN_PROJECTION_SEED_SALT,
                    hidden_dim,
                    rank,
                    1,
                )),
                0,
            ));
        }
        Self::new(entries)
    }

    /// Append seeded tanh-RNN base-matrix entries for one compact projection.
    ///
    /// The base matrices are deterministic PRNG outputs (seed + salt + index).
    /// Trainable low-rank residual factors are *not* procedural and are not listed here.
    pub fn push_seeded_tanh_rnn_base(
        &mut self,
        name_prefix: &str,
        seed: u64,
        input_dim: usize,
        hidden_dim: usize,
    ) {
        // One stored seed reconstructs both base matrices (different salts).
        self.entries.push(ProceduralManifestEntry::new(
            format!("{name_prefix}.input_base"),
            ProceduralTensorKind::SeededTanhRnnBase {
                seed,
                salt: TANH_RNN_INPUT_GENERATOR_SALT,
                rows: hidden_dim,
                cols: input_dim,
                stored_seed_bytes: std::mem::size_of::<u64>(),
            },
            std::mem::size_of::<u64>(),
        ));
        self.entries.push(ProceduralManifestEntry::new(
            format!("{name_prefix}.recurrent_base"),
            ProceduralTensorKind::SeededTanhRnnBase {
                seed,
                salt: TANH_RNN_RECURRENT_GENERATOR_SALT,
                rows: hidden_dim,
                cols: hidden_dim,
                stored_seed_bytes: 0,
            },
            0,
        ));
    }

    pub fn total_seed_payload_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.stored_seed_bytes)
            .fold(0usize, usize::saturating_add)
    }

    pub fn total_logical_weight_count(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.kind.logical_weight_count())
            .fold(0usize, usize::saturating_add)
    }

    pub fn total_dense_f32_equivalent_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.kind.dense_f32_equivalent_bytes())
            .fold(0usize, usize::saturating_add)
    }

    pub fn total_packed_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.kind.packed_bytes())
            .fold(0usize, usize::saturating_add)
    }

    pub fn summary(&self) -> ManifestSummary {
        ManifestSummary {
            schema_version: self.schema_version,
            entry_count: self.entries.len(),
            total_seed_payload_bytes: self.total_seed_payload_bytes(),
            total_logical_weight_count: self.total_logical_weight_count(),
            total_packed_bytes: self.total_packed_bytes(),
            total_dense_f32_equivalent_bytes: self.total_dense_f32_equivalent_bytes(),
        }
    }

    /// Plan row-block reconstruction for every manifest entry under a transient byte budget.
    pub fn plan_for_budget(&self, budget_bytes: usize) -> ManifestBudgetPlan {
        let entries = self
            .entries
            .iter()
            .map(|entry| {
                let (row_count, row_width) = entry.kind.reconstruction_shape();
                let plan = entry.kind.plan_for_budget(budget_bytes);
                ManifestBudgetPlanEntry {
                    name: entry.name.clone(),
                    kind: entry.kind.kind_label().to_string(),
                    row_count,
                    row_width,
                    row_block: plan.row_block,
                    pass_count: plan.passes(),
                    transient_buffer_bytes: plan
                        .row_block
                        .saturating_mul(plan.row_width())
                        .saturating_mul(std::mem::size_of::<f32>()),
                    seed_payload_bytes: entry.stored_seed_bytes,
                    dense_f32_equivalent_bytes: entry.kind.dense_f32_equivalent_bytes(),
                }
            })
            .collect();
        ManifestBudgetPlan {
            budget_bytes,
            entries,
        }
    }
}

/// Compact seed-based recipe for reconstructing a logical weight tensor on demand.
///
/// The recipe itself is only the shape + scheme + 64-bit seed. It can regenerate
/// any weight, any row, or the whole tensor deterministically, which makes the
/// compute-for-memory trade-off explicit: store the seed, or spend compute to
/// reconstruct weights when needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProceduralTensorRecipe {
    pub input_width: usize,
    pub output_width: usize,
    pub seed: u64,
    pub scheme: WeightScheme,
}

impl ProceduralTensorRecipe {
    pub fn new(input_width: usize, output_width: usize, seed: u64, scheme: WeightScheme) -> Self {
        Self {
            input_width,
            output_width,
            seed,
            scheme,
        }
    }

    pub fn ternary(input_width: usize, output_width: usize, seed: u64) -> Self {
        Self::new(
            input_width,
            output_width,
            seed,
            WeightScheme::BalancedTernary,
        )
    }

    pub fn weight_count(&self) -> usize {
        self.input_width.saturating_mul(self.output_width)
    }

    /// Bytes for the recipe payload itself (one u64 seed). The shape/scheme are
    /// structural metadata and are reported separately by callers when relevant.
    pub fn seed_payload_bytes(&self) -> usize {
        std::mem::size_of::<u64>()
    }

    pub fn dense_f32_weight_bytes(&self) -> usize {
        self.weight_count()
            .saturating_mul(std::mem::size_of::<f32>())
    }

    pub fn packed_weight_bytes(&self) -> usize {
        packed_len(self.weight_count(), self.scheme)
    }

    #[inline]
    pub fn weight_at_index(&self, index: usize) -> i8 {
        debug_assert!(index < self.weight_count());
        self.scheme.generate(self.seed, index)
    }

    #[inline]
    pub fn weight_at(&self, row: usize, column: usize) -> i8 {
        debug_assert!(row < self.input_width && column < self.output_width);
        self.weight_at_index(row * self.output_width + column)
    }

    pub fn materialize_f32(&self) -> Vec<f32> {
        (0..self.weight_count())
            .map(|index| self.weight_at_index(index) as f32)
            .collect()
    }

    /// Reconstruct a single output row without materializing the full tensor.
    pub fn reconstruct_row(&self, row: usize) -> Vec<f32> {
        debug_assert!(row < self.input_width);
        let start = row * self.output_width;
        (0..self.output_width)
            .map(|column| self.weight_at_index(start + column) as f32)
            .collect()
    }

    /// Materialize only a contiguous row block `row_start..row_end` (end exclusive).
    /// This is the explicit compute-for-memory knob: smaller blocks keep less
    /// transient weight memory at the cost of more frequent reconstruction.
    pub fn materialize_row_block_f32(&self, row_start: usize, row_count: usize) -> Vec<f32> {
        let row_end = row_start.saturating_add(row_count).min(self.input_width);
        let actual_rows = row_end.saturating_sub(row_start);
        let mut block = Vec::with_capacity(actual_rows.saturating_mul(self.output_width));
        for row in row_start..row_end {
            let start = row * self.output_width;
            for column in 0..self.output_width {
                block.push(self.weight_at_index(start + column) as f32);
            }
        }
        block
    }

    /// Matrix-vector multiply by regenerating weights on the fly (no dense matrix).
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let mut output = vec![0.0_f32; self.output_width];
        for (row, input_value) in input.iter().copied().enumerate() {
            let row_offset = row * self.output_width;
            for (column, output_value) in output.iter_mut().enumerate() {
                *output_value += input_value * self.weight_at_index(row_offset + column) as f32;
            }
        }
        Ok(output)
    }

    /// Matrix-vector multiply using a caller-provided packed weight buffer.
    pub fn forward_packed(&self, input: &[f32], packed: &[u8]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let expected_len = self.packed_weight_bytes();
        if packed.len() != expected_len {
            return Err("Packed procedural weight payload has an unexpected length.".to_string());
        }
        let mut output = vec![0.0_f32; self.output_width];
        for (row, input_value) in input.iter().copied().enumerate() {
            let row_offset = row * self.output_width;
            for (column, output_value) in output.iter_mut().enumerate() {
                let weight = unpack_scheme_weight(packed, row_offset + column, self.scheme)? as f32;
                *output_value += input_value * weight;
            }
        }
        Ok(output)
    }

    /// Matrix-vector multiply that materializes only `row_block` rows at a time.
    /// This keeps transient weight memory bounded to `row_block * output_width * 4`
    /// bytes while still reusing reconstructed rows within the block.
    pub fn forward_row_blocked(&self, input: &[f32], row_block: usize) -> Result<Vec<f32>, String> {
        if input.len() != self.input_width {
            return Err(format!(
                "Expected {} input values, received {}.",
                self.input_width,
                input.len()
            ));
        }
        let row_block = row_block.max(1);
        let mut output = vec![0.0_f32; self.output_width];
        let mut row_start = 0usize;
        while row_start < self.input_width {
            let row_end = row_start.saturating_add(row_block).min(self.input_width);
            let block = self.materialize_row_block_f32(row_start, row_end - row_start);
            for (block_row, row) in (row_start..row_end).enumerate() {
                let input_value = input[row];
                let block_offset = block_row * self.output_width;
                for column in 0..self.output_width {
                    output[column] += input_value * block[block_offset + column];
                }
            }
            row_start = row_end;
        }
        Ok(output)
    }
}

fn packed_len(weight_count: usize, scheme: WeightScheme) -> usize {
    weight_count.div_ceil(scheme.values_per_packed_byte())
}

/// Pack procedurally generated weights into a compact byte buffer using the
/// scheme's small-integer radix codec.
pub fn pack_scheme_weights(seed: u64, weight_count: usize, scheme: WeightScheme) -> Vec<u8> {
    let values_per_byte = scheme.values_per_packed_byte();
    let radix = scheme.radix();
    let mut packed = Vec::with_capacity(packed_len(weight_count, scheme));
    for group_start in (0..weight_count).step_by(values_per_byte) {
        let mut encoded: u16 = 0;
        let mut place_value: u16 = 1;
        for offset in 0..values_per_byte {
            let index = group_start + offset;
            let value = if index < weight_count {
                scheme.generate(seed, index)
            } else {
                // Neutral padding for unused slots (0 for ternary/quinary, -1 for bipolar).
                match scheme {
                    WeightScheme::Bipolar => -1,
                    WeightScheme::BalancedTernary | WeightScheme::Quinary => 0,
                }
            };
            encoded += u16::from(scheme.encode_offset(value)) * place_value;
            place_value *= radix;
        }
        debug_assert!(encoded <= u16::from(u8::MAX) || scheme == WeightScheme::Bipolar);
        packed.push(encoded as u8);
    }
    packed
}

pub fn unpack_scheme_weight(
    packed: &[u8],
    index: usize,
    scheme: WeightScheme,
) -> Result<i8, String> {
    let values_per_byte = scheme.values_per_packed_byte();
    let byte_index = index / values_per_byte;
    let Some(&byte) = packed.get(byte_index) else {
        return Err(
            "Packed procedural weight payload ended before all weights were decoded.".to_string(),
        );
    };
    let radix = scheme.radix();
    let max_encoded = match scheme {
        WeightScheme::BalancedTernary => 242_u16, // 3^5 - 1
        WeightScheme::Bipolar => 255_u16,         // 2^8 - 1
        WeightScheme::Quinary => 124_u16,         // 5^3 - 1
    };
    let encoded = u16::from(byte);
    if encoded > max_encoded {
        return Err(format!(
            "Packed {} byte is outside the valid code range.",
            scheme.label()
        ));
    }
    let place_value = radix.pow((index % values_per_byte) as u32);
    let digit = ((encoded / place_value) % radix) as u8;
    scheme.decode_offset(digit)
}

/// Pack a 3D/4D-keyed readout tensor using the balanced-ternary 5-trits-per-byte codec.
///
/// The canonical flat order is `(context_bucket * vocabulary_size + output) * rank + basis`,
/// matching `ReadoutTensorRecipe::flat_index`.
pub fn pack_readout_ternary(recipe: ReadoutTensorRecipe) -> Vec<u8> {
    let weight_count = recipe.weight_count();
    let mut packed = Vec::with_capacity(packed_len(weight_count, WeightScheme::BalancedTernary));
    for group_start in (0..weight_count).step_by(5) {
        let mut encoded: u16 = 0;
        let mut place_value: u16 = 1;
        for offset in 0..5 {
            let index = group_start + offset;
            let value = if index < weight_count {
                recipe.weight_at_flat_index(index)
            } else {
                0
            };
            encoded += (value + 1) as u16 * place_value;
            place_value *= 3;
        }
        packed.push(encoded as u8);
    }
    packed
}

/// Pack five ternary values into one byte using base-3 digits. The theoretical alphabet
/// needs log2(3) ≈ 1.585 bits per weight; this simple codec uses 1.6 bits per weight.
pub fn pack_seeded_ternary(seed: u64, weight_count: usize) -> Vec<u8> {
    pack_scheme_weights(seed, weight_count, WeightScheme::BalancedTernary)
}

pub(crate) fn unpack_trit(packed: &[u8], index: usize) -> Result<i8, String> {
    unpack_scheme_weight(packed, index, WeightScheme::BalancedTernary)
}

#[derive(Debug, Clone, Copy)]
pub struct SeededTernaryLinear {
    pub input_width: usize,
    pub output_width: usize,
    pub seed: u64,
}

impl SeededTernaryLinear {
    pub fn new(input_width: usize, output_width: usize, seed: u64) -> Self {
        Self {
            input_width,
            output_width,
            seed,
        }
    }

    pub fn recipe(&self) -> ProceduralTensorRecipe {
        ProceduralTensorRecipe::ternary(self.input_width, self.output_width, self.seed)
    }

    pub fn parameter_bytes(&self) -> usize {
        std::mem::size_of::<u64>()
    }

    pub fn dense_f32_weight_bytes(&self) -> usize {
        self.input_width
            .saturating_mul(self.output_width)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    pub fn generated_weight(&self, row: usize, column: usize) -> f32 {
        debug_assert!(row < self.input_width && column < self.output_width);
        ternary_weight(
            self.seed,
            row.saturating_mul(self.output_width).saturating_add(column),
        ) as f32
    }

    /// Multiplies by deterministic ternary weights without allocating the dense matrix.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        self.recipe().forward(input)
    }

    pub fn materialize_f32(&self) -> Vec<f32> {
        self.recipe().materialize_f32()
    }

    fn forward_packed(&self, input: &[f32], packed: &[u8]) -> Result<Vec<f32>, String> {
        self.recipe().forward_packed(input, packed)
    }
}

fn ternary_weight(seed: u64, index: usize) -> i8 {
    WeightScheme::BalancedTernary.generate(seed, index)
}

/// Demonstrate that regenerating weights produces the same linear result as a stored matrix.
/// Reported sizes count only the model parameters and active input/output vectors, not the OS,
/// Rust runtime, allocator, code, or other process memory.
pub fn run_weight_benchmark() -> Result<BenchmarkReport, String> {
    let input_width = 256;
    let output_width = 192;
    let seed = 0x5eed_cafe_77aa_1234;
    let layer = SeededTernaryLinear::new(input_width, output_width, seed);
    let input = (0..input_width)
        .map(|index| ((index as f32 * 0.017).sin() * 0.75) + 0.1)
        .collect::<Vec<_>>();
    let dense = layer.materialize_f32();
    let packed = pack_seeded_ternary(seed, input_width * output_width);
    let repetitions = 8;

    let procedural_start = Instant::now();
    let mut procedural_output = Vec::new();
    for _ in 0..repetitions {
        procedural_output = layer.forward(black_box(&input))?;
        black_box(&procedural_output);
    }
    let procedural_elapsed = procedural_start.elapsed();

    let packed_start = Instant::now();
    let mut packed_output = Vec::new();
    for _ in 0..repetitions {
        packed_output = layer.forward_packed(black_box(&input), black_box(&packed))?;
        black_box(&packed_output);
    }
    let packed_ternary_elapsed = packed_start.elapsed();

    let materialized_start = Instant::now();
    let mut materialized_output = vec![0.0_f32; output_width];
    for _ in 0..repetitions {
        materialized_output.fill(0.0);
        for (row, input_value) in input.iter().copied().enumerate() {
            let start = row * output_width;
            for (column, output_value) in materialized_output.iter_mut().enumerate() {
                *output_value += input_value * dense[start + column];
            }
        }
        black_box(&materialized_output);
    }
    let materialized_elapsed = materialized_start.elapsed();
    let maximum_output_difference = procedural_output
        .iter()
        .zip(&materialized_output)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    let maximum_packed_output_difference = packed_output
        .iter()
        .zip(&materialized_output)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);

    Ok(BenchmarkReport {
        input_width,
        output_width,
        generated_weight_count: input_width * output_width,
        seed_payload_bytes: layer.parameter_bytes(),
        packed_ternary_weight_bytes: packed.len(),
        dense_f32_weight_bytes: layer.dense_f32_weight_bytes(),
        activation_payload_bytes: (input_width + output_width) * std::mem::size_of::<f32>(),
        procedural_elapsed,
        packed_ternary_elapsed,
        materialized_elapsed,
        maximum_output_difference,
        maximum_packed_output_difference,
    })
}

#[derive(Debug, Clone)]
pub struct ReconstructionTradeoffReport {
    pub recipe: ProceduralTensorRecipe,
    pub weight_count: usize,
    pub seed_payload_bytes: usize,
    pub packed_payload_bytes: usize,
    pub dense_f32_payload_bytes: usize,
    pub row_block: usize,
    pub row_block_payload_bytes: usize,
    pub on_the_fly_elapsed: Duration,
    pub packed_elapsed: Duration,
    pub row_block_elapsed: Duration,
    pub dense_materialized_elapsed: Duration,
    pub maximum_row_block_difference: f32,
    pub maximum_on_the_fly_difference: f32,
    pub maximum_packed_difference: f32,
}

/// Choose how many rows to materialize at once so the transient f32 buffer fits within
/// `budget_bytes`. Returns a value in `1..=input_width.max(1)`.
///
/// This is the compute-for-memory knob for seed-based reconstruction: a smaller budget
/// means fewer rows resident at once and more reconstruction passes.
pub fn plan_row_block_for_budget(
    input_width: usize,
    output_width: usize,
    budget_bytes: usize,
) -> usize {
    let rows = input_width.max(1);
    let cols = output_width.max(1);
    let bytes_per_row = cols.saturating_mul(std::mem::size_of::<f32>());
    if bytes_per_row == 0 {
        return rows;
    }
    (budget_bytes / bytes_per_row).clamp(1, rows)
}

/// A concrete compute-for-memory plan for reconstructing a procedural tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconstructionPlan {
    pub input_width: usize,
    pub output_width: usize,
    pub row_block: usize,
    pub row_block_count: usize,
    pub transient_f32_bytes: usize,
    pub persistent_seed_bytes: usize,
    pub persistent_packed_bytes: usize,
    pub dense_f32_bytes: usize,
}

impl ReconstructionPlan {
    /// Number of row-block passes needed to reconstruct the whole tensor.
    /// Alias for `row_block_count`, in the vocabulary of the budget planners.
    pub fn passes(&self) -> usize {
        self.row_block_count
    }

    /// Width of one reconstructed row. Alias for `output_width`, in the
    /// vocabulary of the budget planners.
    pub fn row_width(&self) -> usize {
        self.output_width
    }

    /// Plan row-blocked reconstruction for an arbitrary 2D shape under a
    /// transient-buffer budget (`budget_bytes` caps the f32 row buffer).
    pub fn for_shape(
        input_width: usize,
        output_width: usize,
        persistent_seed_bytes: usize,
        persistent_packed_bytes: usize,
        dense_f32_bytes: usize,
        budget_bytes: usize,
    ) -> Self {
        let row_block = plan_row_block_for_budget(input_width, output_width, budget_bytes);
        Self::for_shape_with_row_block(
            input_width,
            output_width,
            row_block,
            persistent_seed_bytes,
            persistent_packed_bytes,
            dense_f32_bytes,
        )
    }

    /// Plan row-blocked reconstruction for an arbitrary 2D shape with an
    /// explicit `row_block` (rows materialized per pass), clamped to
    /// `1..=input_width.max(1)` like the budget planner.
    pub fn for_shape_with_row_block(
        input_width: usize,
        output_width: usize,
        row_block: usize,
        persistent_seed_bytes: usize,
        persistent_packed_bytes: usize,
        dense_f32_bytes: usize,
    ) -> Self {
        let row_block = row_block.clamp(1, input_width.max(1));
        let row_block_count = if input_width == 0 {
            0
        } else {
            input_width.div_ceil(row_block)
        };
        let transient_f32_bytes = row_block
            .saturating_mul(output_width)
            .saturating_mul(std::mem::size_of::<f32>());
        Self {
            input_width,
            output_width,
            row_block,
            row_block_count,
            transient_f32_bytes,
            persistent_seed_bytes,
            persistent_packed_bytes,
            dense_f32_bytes,
        }
    }

    /// Plan row-blocked reconstruction under a transient-buffer budget.
    ///
    /// `budget_bytes` caps the transient f32 row buffer. The seed payload is always
    /// 8 bytes; the packed payload is shown for comparison.
    pub fn for_budget(recipe: ProceduralTensorRecipe, budget_bytes: usize) -> Self {
        Self::for_shape(
            recipe.input_width,
            recipe.output_width,
            recipe.seed_payload_bytes(),
            recipe.packed_weight_bytes(),
            recipe.dense_f32_weight_bytes(),
            budget_bytes,
        )
    }

    /// Plan reconstruction for a 4D-keyed readout tensor viewed as
    /// `(context_buckets * vocabulary_size) x rank` rows.
    pub fn for_readout(recipe: ReadoutTensorRecipe, budget_bytes: usize) -> Self {
        Self::for_shape(
            recipe
                .context_buckets
                .saturating_mul(recipe.vocabulary_size),
            recipe.rank,
            recipe.seed_payload_bytes(),
            recipe.packed_ternary_bytes(),
            recipe.dense_f32_equivalent_bytes(),
            budget_bytes,
        )
    }

    /// Plan reconstruction for a readout tensor viewed as
    /// `context_buckets x (vocabulary_size * rank)` rows — one row per context
    /// bucket, matching `ReadoutTensorRecipe::materialize_row_block` — with an
    /// explicit `row_block` of context buckets materialized per pass.
    pub fn for_readout_row_block(recipe: ReadoutTensorRecipe, row_block: usize) -> Self {
        Self::for_shape_with_row_block(
            recipe.context_buckets,
            recipe.output_width(),
            row_block,
            recipe.seed_payload_bytes(),
            recipe.packed_ternary_bytes(),
            recipe.dense_f32_equivalent_bytes(),
        )
    }

    /// Plan that materializes the full tensor at once (maximum transient memory).
    pub fn full_materialization(recipe: ProceduralTensorRecipe) -> Self {
        Self::for_budget(recipe, recipe.dense_f32_weight_bytes())
    }

    /// Plan that keeps only one row materialized at a time (minimum transient memory).
    pub fn minimal_transient(recipe: ProceduralTensorRecipe) -> Self {
        Self::for_budget(
            recipe,
            recipe
                .output_width
                .max(1)
                .saturating_mul(std::mem::size_of::<f32>()),
        )
    }
}

/// Measure the compute-for-memory trade-off for one procedural tensor recipe.
///
/// This compares four execution modes on the same deterministic weights:
/// - on-the-fly regeneration (smallest persistent weight payload: just the seed)
/// - packed decode (compact stored payload, no float matrix)
/// - row-block materialization (bounded transient dense buffer)
/// - full dense materialization (largest transient/persistent payload, simplest multiply)
///
/// The report is a local CPU microbenchmark, not a peak-RAM measurement.
pub fn run_reconstruction_tradeoff_benchmark(
    input_width: usize,
    output_width: usize,
    row_block: usize,
    scheme: WeightScheme,
) -> Result<ReconstructionTradeoffReport, String> {
    if input_width == 0 || output_width == 0 {
        return Err("Procedural benchmark dimensions must be non-zero.".to_string());
    }
    let row_block = row_block.clamp(1, input_width);
    let seed = 0x5eed_cafe_77aa_1234 ^ (scheme as u64).wrapping_mul(0x1000_0001);
    let recipe = ProceduralTensorRecipe::new(input_width, output_width, seed, scheme);
    let input = (0..input_width)
        .map(|index| ((index as f32 * 0.017).sin() * 0.75) + 0.1)
        .collect::<Vec<_>>();
    let packed = pack_scheme_weights(seed, recipe.weight_count(), scheme);
    let dense = recipe.materialize_f32();
    let repetitions = 8;

    let on_the_fly_start = Instant::now();
    let mut on_the_fly_output = Vec::new();
    for _ in 0..repetitions {
        on_the_fly_output = recipe.forward(black_box(&input))?;
        black_box(&on_the_fly_output);
    }
    let on_the_fly_elapsed = on_the_fly_start.elapsed();

    let packed_start = Instant::now();
    let mut packed_output = Vec::new();
    for _ in 0..repetitions {
        packed_output = recipe.forward_packed(black_box(&input), black_box(&packed))?;
        black_box(&packed_output);
    }
    let packed_elapsed = packed_start.elapsed();

    let row_block_start = Instant::now();
    let mut row_block_output = Vec::new();
    for _ in 0..repetitions {
        row_block_output = recipe.forward_row_blocked(black_box(&input), row_block)?;
        black_box(&row_block_output);
    }
    let row_block_elapsed = row_block_start.elapsed();

    let dense_start = Instant::now();
    let mut dense_output = vec![0.0_f32; output_width];
    for _ in 0..repetitions {
        dense_output.fill(0.0);
        for (row, input_value) in input.iter().copied().enumerate() {
            let start = row * output_width;
            for (column, output_value) in dense_output.iter_mut().enumerate() {
                *output_value += input_value * dense[start + column];
            }
        }
        black_box(&dense_output);
    }
    let dense_materialized_elapsed = dense_start.elapsed();

    let max_diff = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max)
    };

    Ok(ReconstructionTradeoffReport {
        recipe,
        weight_count: recipe.weight_count(),
        seed_payload_bytes: recipe.seed_payload_bytes(),
        packed_payload_bytes: packed.len(),
        dense_f32_payload_bytes: recipe.dense_f32_weight_bytes(),
        row_block,
        row_block_payload_bytes: row_block
            .saturating_mul(output_width)
            .saturating_mul(std::mem::size_of::<f32>()),
        on_the_fly_elapsed,
        packed_elapsed,
        row_block_elapsed,
        dense_materialized_elapsed,
        maximum_row_block_difference: max_diff(&row_block_output, &dense_output),
        maximum_on_the_fly_difference: max_diff(&on_the_fly_output, &dense_output),
        maximum_packed_difference: max_diff(&packed_output, &dense_output),
    })
}

#[derive(Debug, Clone)]
pub struct ReadoutReconstructionBenchmark {
    pub context_buckets: usize,
    pub vocabulary_size: usize,
    pub rank: usize,
    pub weight_count: usize,
    pub seed_payload_bytes: usize,
    pub packed_payload_bytes: usize,
    pub dense_f32_payload_bytes: usize,
    pub row_block: usize,
    pub row_block_payload_bytes: usize,
    pub on_the_fly_elapsed: Duration,
    pub packed_elapsed: Duration,
    pub row_block_elapsed: Duration,
    pub dense_elapsed: Duration,
    pub maximum_on_the_fly_difference: f32,
    pub maximum_packed_difference: f32,
    pub maximum_row_block_difference: f32,
}

/// Benchmark seed-vs-packed-vs-dense reconstruction for the real 3D readout shape.
///
/// The workload matches the readout's core accumulation:
/// `logit[context, output] += coeff[context, basis] * feature[basis] * trit(context, output, basis)`.
/// It is a local CPU microbenchmark, not a model-quality or peak-RAM measurement.
pub fn run_readout_reconstruction_benchmark(
    context_buckets: usize,
    vocabulary_size: usize,
    rank: usize,
    row_block: usize,
) -> Result<ReadoutReconstructionBenchmark, String> {
    if context_buckets == 0 || vocabulary_size == 0 || rank == 0 {
        return Err("Readout benchmark dimensions must be non-zero.".to_string());
    }
    let recipe = ReadoutTensorRecipe::new(
        0x5EED_CAFE_77AA_1234,
        context_buckets,
        vocabulary_size,
        rank,
    );
    let row_block = row_block.clamp(1, context_buckets.saturating_mul(vocabulary_size));
    let weight_count = recipe.weight_count();
    let packed = recipe.pack_ternary();
    let dense = (0..weight_count)
        .map(|index| recipe.weight_at_flat_index(index) as f32)
        .collect::<Vec<_>>();
    let coefficients = (0..context_buckets * rank)
        .map(|index| ((index as f32 * 0.013).sin() * 0.25) + 0.05)
        .collect::<Vec<_>>();
    let features = (0..rank)
        .map(|index| ((index as f32 * 0.17).cos() * 0.5) - 0.1)
        .collect::<Vec<_>>();
    let repetitions = 6;
    let output_len = context_buckets * vocabulary_size;

    let mut on_the_fly_logits = vec![0.0_f32; output_len];
    let on_the_fly_start = Instant::now();
    for _ in 0..repetitions {
        on_the_fly_logits.fill(0.0);
        for context in 0..context_buckets {
            for output in 0..vocabulary_size {
                let mut logit = 0.0_f32;
                let row = context * vocabulary_size + output;
                for basis in 0..rank {
                    let coeff = coefficients[context * rank + basis];
                    let feature = features[basis];
                    logit += coeff * feature * recipe.weight_at(context, output, basis) as f32;
                }
                on_the_fly_logits[row] = logit;
            }
        }
        black_box(&on_the_fly_logits);
    }
    let on_the_fly_elapsed = on_the_fly_start.elapsed();

    let mut packed_logits = vec![0.0_f32; output_len];
    let packed_start = Instant::now();
    for _ in 0..repetitions {
        packed_logits.fill(0.0);
        for context in 0..context_buckets {
            for output in 0..vocabulary_size {
                let mut logit = 0.0_f32;
                let row = context * vocabulary_size + output;
                for basis in 0..rank {
                    let coeff = coefficients[context * rank + basis];
                    let feature = features[basis];
                    let flat = recipe.flat_index(context, output, basis);
                    logit += coeff * feature * unpack_trit(&packed, flat)? as f32;
                }
                packed_logits[row] = logit;
            }
        }
        black_box(&packed_logits);
    }
    let packed_elapsed = packed_start.elapsed();

    let mut row_block_logits = vec![0.0_f32; output_len];
    let row_block_start = Instant::now();
    for _ in 0..repetitions {
        row_block_logits.fill(0.0);
        let mut row_start = 0usize;
        while row_start < output_len {
            let row_end = row_start.saturating_add(row_block).min(output_len);
            let actual_rows = row_end - row_start;
            let mut block = Vec::with_capacity(actual_rows * rank);
            for row in row_start..row_end {
                let context = row / vocabulary_size;
                let output = row % vocabulary_size;
                for basis in 0..rank {
                    block.push(recipe.weight_at(context, output, basis) as f32);
                }
            }
            for (block_row, row) in (row_start..row_end).enumerate() {
                let context = row / vocabulary_size;
                let mut logit = 0.0_f32;
                let block_offset = block_row * rank;
                for basis in 0..rank {
                    let coeff = coefficients[context * rank + basis];
                    let feature = features[basis];
                    logit += coeff * feature * block[block_offset + basis];
                }
                row_block_logits[row] = logit;
            }
            row_start = row_end;
        }
        black_box(&row_block_logits);
    }
    let row_block_elapsed = row_block_start.elapsed();

    let mut dense_logits = vec![0.0_f32; output_len];
    let dense_start = Instant::now();
    for _ in 0..repetitions {
        dense_logits.fill(0.0);
        for context in 0..context_buckets {
            for output in 0..vocabulary_size {
                let mut logit = 0.0_f32;
                let row = context * vocabulary_size + output;
                let base = row * rank;
                for basis in 0..rank {
                    let coeff = coefficients[context * rank + basis];
                    let feature = features[basis];
                    logit += coeff * feature * dense[base + basis];
                }
                dense_logits[row] = logit;
            }
        }
        black_box(&dense_logits);
    }
    let dense_elapsed = dense_start.elapsed();

    let max_diff = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max)
    };

    Ok(ReadoutReconstructionBenchmark {
        context_buckets,
        vocabulary_size,
        rank,
        weight_count,
        seed_payload_bytes: recipe.seed_payload_bytes(),
        packed_payload_bytes: packed.len(),
        dense_f32_payload_bytes: recipe.dense_f32_equivalent_bytes(),
        row_block,
        row_block_payload_bytes: row_block
            .saturating_mul(rank)
            .saturating_mul(std::mem::size_of::<f32>()),
        on_the_fly_elapsed,
        packed_elapsed,
        row_block_elapsed,
        dense_elapsed,
        maximum_on_the_fly_difference: max_diff(&on_the_fly_logits, &dense_logits),
        maximum_packed_difference: max_diff(&packed_logits, &dense_logits),
        maximum_row_block_difference: max_diff(&row_block_logits, &dense_logits),
    })
}

#[derive(Debug, Clone)]
pub struct HypernetworkReconstructionBenchmark {
    pub input_width: usize,
    pub output_width: usize,
    pub generator_hidden_width: usize,
    pub coordinate_features: HypernetworkCoordinateFeatures,
    pub weight_count: usize,
    pub seed_payload_bytes: usize,
    pub generator_parameter_count: usize,
    pub dense_f32_payload_bytes: usize,
    pub row_block: usize,
    pub row_block_payload_bytes: usize,
    pub on_the_fly_elapsed: Duration,
    pub row_block_elapsed: Duration,
    pub dense_materialized_elapsed: Duration,
    pub maximum_on_the_fly_difference: f32,
    pub maximum_row_block_difference: f32,
}

/// Benchmark hypernetwork reconstruction: on-the-fly coordinate generation vs row-block
/// materialization vs full dense materialization. Local CPU microbenchmark only.
pub fn run_hypernetwork_reconstruction_benchmark(
    input_width: usize,
    output_width: usize,
    generator_hidden_width: usize,
    row_block: usize,
) -> Result<HypernetworkReconstructionBenchmark, String> {
    if input_width == 0 || output_width == 0 {
        return Err("Hypernetwork benchmark dimensions must be non-zero.".to_string());
    }
    let recipe = HypernetworkRecipe::new(
        input_width,
        output_width,
        0x5eed_cafe_77aa_1234,
        generator_hidden_width,
    );
    let row_block = row_block.clamp(1, input_width);
    let input = (0..input_width)
        .map(|index| ((index as f32 * 0.017).sin() * 0.75) + 0.1)
        .collect::<Vec<_>>();
    let dense = recipe.materialize_f32();
    let repetitions = 6;

    let on_the_fly_start = Instant::now();
    let mut on_the_fly_output = Vec::new();
    for _ in 0..repetitions {
        on_the_fly_output = recipe.forward(black_box(&input))?;
        black_box(&on_the_fly_output);
    }
    let on_the_fly_elapsed = on_the_fly_start.elapsed();

    let row_block_start = Instant::now();
    let mut row_block_output = Vec::new();
    for _ in 0..repetitions {
        row_block_output = recipe.forward_row_blocked(black_box(&input), row_block)?;
        black_box(&row_block_output);
    }
    let row_block_elapsed = row_block_start.elapsed();

    let dense_start = Instant::now();
    let mut dense_output = vec![0.0_f32; output_width];
    for _ in 0..repetitions {
        dense_output.fill(0.0);
        for (row, input_value) in input.iter().copied().enumerate() {
            let start = row * output_width;
            for (column, output_value) in dense_output.iter_mut().enumerate() {
                *output_value += input_value * dense[start + column];
            }
        }
        black_box(&dense_output);
    }
    let dense_materialized_elapsed = dense_start.elapsed();

    let max_diff = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max)
    };

    Ok(HypernetworkReconstructionBenchmark {
        input_width,
        output_width,
        generator_hidden_width: recipe.hidden_width,
        coordinate_features: recipe.features,
        weight_count: recipe.weight_count(),
        seed_payload_bytes: recipe.seed_payload_bytes(),
        generator_parameter_count: recipe.generator_parameter_count(),
        dense_f32_payload_bytes: recipe.dense_f32_weight_bytes(),
        row_block,
        row_block_payload_bytes: row_block
            .saturating_mul(output_width)
            .saturating_mul(std::mem::size_of::<f32>()),
        on_the_fly_elapsed,
        row_block_elapsed,
        dense_materialized_elapsed,
        maximum_on_the_fly_difference: max_diff(&on_the_fly_output, &dense_output),
        maximum_row_block_difference: max_diff(&row_block_output, &dense_output),
    })
}

#[derive(Debug, Clone)]
pub struct SchemeBenchmark {
    pub scheme: WeightScheme,
    pub weight_count: usize,
    pub seed_payload_bytes: usize,
    pub packed_payload_bytes: usize,
    pub dense_f32_payload_bytes: usize,
    pub packed_bits_per_weight: f32,
    pub on_the_fly_elapsed: Duration,
    pub packed_decode_elapsed: Duration,
    pub dense_elapsed: Duration,
    pub maximum_on_the_fly_difference: f32,
    pub maximum_packed_difference: f32,
}

#[derive(Debug, Clone)]
pub struct SchemeComparisonReport {
    pub input_width: usize,
    pub output_width: usize,
    pub schemes: Vec<SchemeBenchmark>,
}

/// Compare procedural generation schemes on the same shape.
///
/// This makes the seed-vs-packed-vs-dense trade-off visible across weight
/// alphabets, not just balanced ternary.
pub fn run_scheme_comparison(
    input_width: usize,
    output_width: usize,
) -> Result<SchemeComparisonReport, String> {
    if input_width == 0 || output_width == 0 {
        return Err("Procedural benchmark dimensions must be non-zero.".to_string());
    }
    let mut schemes = Vec::with_capacity(WeightScheme::ALL.len());
    for (scheme_index, scheme) in WeightScheme::ALL.into_iter().enumerate() {
        let seed = 0xA11C_E5EE_D000_0000 ^ (scheme_index as u64);
        let recipe = ProceduralTensorRecipe::new(input_width, output_width, seed, scheme);
        let input = (0..input_width)
            .map(|index| ((index as f32 * 0.013).cos() * 0.5 + (index as f32 * 0.001)))
            .collect::<Vec<_>>();
        let dense = recipe.materialize_f32();
        let packed = pack_scheme_weights(seed, recipe.weight_count(), scheme);
        let repetitions = 6;

        let on_the_fly_start = Instant::now();
        let mut on_the_fly_output = Vec::new();
        for _ in 0..repetitions {
            on_the_fly_output = recipe.forward(black_box(&input))?;
            black_box(&on_the_fly_output);
        }
        let on_the_fly_elapsed = on_the_fly_start.elapsed();

        let packed_start = Instant::now();
        let mut packed_output = Vec::new();
        for _ in 0..repetitions {
            packed_output = recipe.forward_packed(black_box(&input), black_box(&packed))?;
            black_box(&packed_output);
        }
        let packed_decode_elapsed = packed_start.elapsed();

        let dense_start = Instant::now();
        let mut dense_output = vec![0.0_f32; output_width];
        for _ in 0..repetitions {
            dense_output.fill(0.0);
            for (row, input_value) in input.iter().copied().enumerate() {
                let start = row * output_width;
                for (column, output_value) in dense_output.iter_mut().enumerate() {
                    *output_value += input_value * dense[start + column];
                }
            }
            black_box(&dense_output);
        }
        let dense_elapsed = dense_start.elapsed();
        let maximum_packed_difference = packed_output
            .iter()
            .zip(&dense_output)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        let maximum_on_the_fly_difference = on_the_fly_output
            .iter()
            .zip(&dense_output)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);

        schemes.push(SchemeBenchmark {
            scheme,
            weight_count: recipe.weight_count(),
            seed_payload_bytes: recipe.seed_payload_bytes(),
            packed_payload_bytes: packed.len(),
            dense_f32_payload_bytes: recipe.dense_f32_weight_bytes(),
            packed_bits_per_weight: scheme.packed_bits_per_weight(),
            on_the_fly_elapsed,
            packed_decode_elapsed,
            dense_elapsed,
            maximum_on_the_fly_difference,
            maximum_packed_difference,
        });
    }

    Ok(SchemeComparisonReport {
        input_width,
        output_width,
        schemes,
    })
}

/// Optimize a tiny 2-8-1 ternary network on the four XOR examples by mutating only three seeds.
/// This is a research demonstration of seed-space search, not a language-model training recipe.
pub fn train_xor_with_seed_search() -> SeedTrainingReport {
    const POPULATION: usize = 48;
    const ELITE: usize = 8;
    const GENERATIONS: usize = 80;

    const SEARCH_SEED: u64 = 0x0bad_f00d_51ed_1234;
    let mut rng = SplitMix64::new(SEARCH_SEED);
    let mut population = (0..POPULATION)
        .map(|_| [rng.next(), rng.next(), rng.next()])
        .collect::<Vec<_>>();
    let initial_best_loss = population
        .iter()
        .map(|genome| xor_loss(*genome))
        .fold(f32::INFINITY, f32::min);
    let mut best = population[0];
    let mut best_loss = xor_loss(best);
    let mut candidate_evaluations = population.len();
    let mut completed_generations = 0;
    let mut best_loss_by_generation = Vec::with_capacity(GENERATIONS);

    for generation in 0..GENERATIONS {
        population.sort_by(|left, right| xor_loss(*left).total_cmp(&xor_loss(*right)));
        if xor_loss(population[0]) < best_loss {
            best = population[0];
            best_loss = xor_loss(best);
        }
        completed_generations = generation + 1;
        best_loss_by_generation.push(best_loss);
        if best_loss <= 0.001 {
            break;
        }

        let mut next_population = population.iter().take(ELITE).copied().collect::<Vec<_>>();
        while next_population.len() < POPULATION {
            if next_population.len() % 8 == 7 {
                next_population.push([rng.next(), rng.next(), rng.next()]);
                continue;
            }
            let parent = population[rng.index(ELITE)];
            next_population.push(mutate(parent, &mut rng));
        }
        candidate_evaluations += next_population.len() - ELITE;
        population = next_population;
    }
    let (final_loss, final_accuracy_percent) = xor_metrics(best);
    SeedTrainingReport {
        search_seed: SEARCH_SEED,
        initial_best_loss,
        final_loss,
        final_accuracy_percent,
        best_loss_by_generation,
        generations: completed_generations,
        candidate_evaluations,
        seed_count: best.len(),
        seed_payload_bytes: best.len() * std::mem::size_of::<u64>(),
        expanded_weight_count: 2 * 8 + 8,
        best_seeds: best,
    }
}

fn mutate(mut genome: [u64; 3], rng: &mut SplitMix64) -> [u64; 3] {
    for seed in &mut genome {
        let flips = 1 + rng.index(5);
        for _ in 0..flips {
            *seed ^= 1_u64 << rng.index(64);
        }
    }
    genome
}

fn xor_loss(genome: [u64; 3]) -> f32 {
    xor_metrics(genome).0
}

fn xor_metrics(genome: [u64; 3]) -> (f32, f32) {
    let examples = [
        ([-1.0, -1.0], -1.0),
        ([-1.0, 1.0], 1.0),
        ([1.0, -1.0], 1.0),
        ([1.0, 1.0], -1.0),
    ];
    let mut squared_error = 0.0_f32;
    let mut correct = 0_usize;
    for (input, expected) in examples {
        let predicted = xor_network(genome, input);
        squared_error += (predicted - expected).powi(2);
        if predicted.signum() == expected.signum() {
            correct += 1;
        }
    }
    (squared_error / examples.len() as f32, correct as f32 * 25.0)
}

fn xor_network(genome: [u64; 3], input: [f32; 2]) -> f32 {
    let hidden_width = 8;
    let mut hidden = [0.0_f32; 8];
    for (unit, activation) in hidden.iter_mut().enumerate() {
        let weighted_input = input
            .iter()
            .enumerate()
            .map(|(index, value)| {
                value * ternary_weight(genome[0], index * hidden_width + unit) as f32
            })
            .sum::<f32>();
        let bias = ternary_weight(genome[2], unit) as f32 * 0.35;
        *activation = (weighted_input + bias).tanh();
    }
    let output = hidden
        .iter()
        .enumerate()
        .map(|(index, value)| value * ternary_weight(genome[1], index) as f32)
        .sum::<f32>()
        + ternary_weight(genome[2], hidden_width) as f32 * 0.15;
    output.tanh()
}

/// SplitMix64 finalizer shared by the procedural-weight demo and the live model readout.
#[inline]
pub(crate) fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedApproximationReport {
    pub input_width: usize,
    pub output_width: usize,
    pub scheme: WeightScheme,
    pub search_seed: u64,
    pub candidates_evaluated: usize,
    pub initial_mean_squared_error: f32,
    pub best_mean_squared_error: f32,
    pub best_seed: u64,
    pub seed_payload_bytes: usize,
    pub dense_f32_payload_bytes: usize,
}

/// Search seed space for a procedural tensor that best approximates a target matrix.
///
/// This is a bounded, deterministic demo of seed-as-weights: the "model" is an 8-byte
/// seed plus a scheme choice, evaluated against a dense target. It is not a general
/// training algorithm.
pub fn approximate_target_with_seed_search(
    input_width: usize,
    output_width: usize,
    target: &[f32],
    scheme: WeightScheme,
    search_seed: u64,
    candidates: usize,
) -> Result<SeedApproximationReport, String> {
    if input_width == 0 || output_width == 0 {
        return Err("Target dimensions must be non-zero.".to_string());
    }
    let weight_count = input_width.saturating_mul(output_width);
    if target.len() != weight_count {
        return Err(format!(
            "Target length {} does not match {}x{}.",
            target.len(),
            input_width,
            output_width
        ));
    }
    let candidates = candidates.max(1);
    let mut rng = SplitMix64::new(search_seed);
    let mut best_seed = rng.next();
    let mut best_mse = procedural_mse(input_width, output_width, best_seed, scheme, target);
    let initial_mse = best_mse;
    let mut evaluated = 1usize;
    while evaluated < candidates {
        let seed = rng.next();
        let mse = procedural_mse(input_width, output_width, seed, scheme, target);
        if mse < best_mse {
            best_mse = mse;
            best_seed = seed;
        }
        evaluated += 1;
    }
    Ok(SeedApproximationReport {
        input_width,
        output_width,
        scheme,
        search_seed,
        candidates_evaluated: evaluated,
        initial_mean_squared_error: initial_mse,
        best_mean_squared_error: best_mse,
        best_seed,
        seed_payload_bytes: std::mem::size_of::<u64>(),
        dense_f32_payload_bytes: weight_count.saturating_mul(std::mem::size_of::<f32>()),
    })
}

fn procedural_mse(
    input_width: usize,
    output_width: usize,
    seed: u64,
    scheme: WeightScheme,
    target: &[f32],
) -> f32 {
    let recipe = ProceduralTensorRecipe::new(input_width, output_width, seed, scheme);
    let mut total = 0.0_f32;
    for (index, target_value) in target.iter().copied().enumerate() {
        let diff = recipe.weight_at_index(index) as f32 - target_value;
        total += diff * diff;
    }
    total / target.len().max(1) as f32
}

/// Deterministic demo: search for a quinary seed that approximates a fixed random target.
pub fn run_seed_approximation_demo() -> Result<SeedApproximationReport, String> {
    let input_width = 16;
    let output_width = 12;
    let mut rng = SplitMix64::new(0xA771_0000_0000_0001);
    let target = (0..input_width * output_width)
        .map(|_| ((rng.next() % 2001) as f32 / 1000.0) - 1.0)
        .collect::<Vec<_>>();
    approximate_target_with_seed_search(
        input_width,
        output_width,
        &target,
        WeightScheme::Quinary,
        0x5EED_0000_0000_0001,
        256,
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypernetworkApproximationReport {
    pub input_width: usize,
    pub output_width: usize,
    pub generator_hidden_width: usize,
    pub coordinate_features: HypernetworkCoordinateFeatures,
    pub search_seed: u64,
    pub candidates_evaluated: usize,
    pub initial_mean_squared_error: f32,
    pub best_mean_squared_error: f32,
    pub best_seed: u64,
    pub seed_payload_bytes: usize,
    pub dense_f32_payload_bytes: usize,
    pub generator_parameter_count: usize,
}

/// Search seed space for a coordinate-conditioned hypernetwork that approximates a target matrix.
///
/// The "model" is an 8-byte seed that deterministically defines a tiny generator network;
/// the generator then produces the larger target weight matrix from coordinates. This is a
/// bounded demo of hypernetwork-style compute-for-memory trade-off, not a trained meta-learner.
pub fn approximate_target_with_hypernetwork_search(
    input_width: usize,
    output_width: usize,
    hidden_width: usize,
    target: &[f32],
    search_seed: u64,
    candidates: usize,
) -> Result<HypernetworkApproximationReport, String> {
    approximate_target_with_hypernetwork_search_with_features(
        input_width,
        output_width,
        hidden_width,
        HypernetworkCoordinateFeatures::RowColBias,
        target,
        search_seed,
        candidates,
    )
}

/// Like [`approximate_target_with_hypernetwork_search`] but with selectable coordinate features.
pub fn approximate_target_with_hypernetwork_search_with_features(
    input_width: usize,
    output_width: usize,
    hidden_width: usize,
    features: HypernetworkCoordinateFeatures,
    target: &[f32],
    search_seed: u64,
    candidates: usize,
) -> Result<HypernetworkApproximationReport, String> {
    if input_width == 0 || output_width == 0 {
        return Err("Target dimensions must be non-zero.".to_string());
    }
    let weight_count = input_width.saturating_mul(output_width);
    if target.len() != weight_count {
        return Err(format!(
            "Target length {} does not match {}x{}.",
            target.len(),
            input_width,
            output_width
        ));
    }
    let candidates = candidates.max(1);
    let mut rng = SplitMix64::new(search_seed);
    let mut best_seed = rng.next();
    let first = HypernetworkRecipe::with_features(
        input_width,
        output_width,
        best_seed,
        hidden_width,
        features,
    );
    let mut best_mse = hypernetwork_mse(first, target);
    let initial_mse = best_mse;
    let mut evaluated = 1usize;
    while evaluated < candidates {
        let seed = rng.next();
        let recipe = HypernetworkRecipe::with_features(
            input_width,
            output_width,
            seed,
            hidden_width,
            features,
        );
        let mse = hypernetwork_mse(recipe, target);
        if mse < best_mse {
            best_mse = mse;
            best_seed = seed;
        }
        evaluated += 1;
    }
    let best = HypernetworkRecipe::with_features(
        input_width,
        output_width,
        best_seed,
        hidden_width,
        features,
    );
    Ok(HypernetworkApproximationReport {
        input_width,
        output_width,
        generator_hidden_width: best.hidden_width,
        coordinate_features: best.features,
        search_seed,
        candidates_evaluated: evaluated,
        initial_mean_squared_error: initial_mse,
        best_mean_squared_error: best_mse,
        best_seed,
        seed_payload_bytes: best.seed_payload_bytes(),
        dense_f32_payload_bytes: best.dense_f32_weight_bytes(),
        generator_parameter_count: best.generator_parameter_count(),
    })
}

fn hypernetwork_mse(recipe: HypernetworkRecipe, target: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    let mut hidden = vec![0.0_f32; recipe.hidden_width];
    for row in 0..recipe.input_width {
        for col in 0..recipe.output_width {
            let diff = recipe.weight_at_buf(row, col, &mut hidden)
                - target[row * recipe.output_width + col];
            total += diff * diff;
        }
    }
    total / target.len().max(1) as f32
}

/// Deterministic demo: search for a hypernetwork seed that approximates a fixed random target.
pub fn run_hypernetwork_approximation_demo() -> Result<HypernetworkApproximationReport, String> {
    let input_width = 16;
    let output_width = 12;
    let mut rng = SplitMix64::new(0xA771_0000_0000_0001);
    let target = (0..input_width * output_width)
        .map(|_| ((rng.next() % 2001) as f32 / 1000.0) - 1.0)
        .collect::<Vec<_>>();
    approximate_target_with_hypernetwork_search(
        input_width,
        output_width,
        8,
        &target,
        0x5EED_0000_0000_0001,
        256,
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApproximationCandidateReport {
    pub name: String,
    pub seed_payload_bytes: usize,
    pub dense_f32_payload_bytes: usize,
    pub candidates_evaluated: usize,
    pub initial_mean_squared_error: f32,
    pub best_mean_squared_error: f32,
    pub best_seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemeApproximationComparison {
    pub input_width: usize,
    pub output_width: usize,
    pub candidates_per_scheme: usize,
    pub reports: Vec<ApproximationCandidateReport>,
}

/// Compare seed-search approximation across procedural generation families on one target.
///
/// Bounded deterministic demo: same target, same candidate budget, different
/// seed-reconstructable generators. Reports MSE/payload trade-offs, not model quality.
pub fn compare_approximation_schemes_for_target(
    input_width: usize,
    output_width: usize,
    target: &[f32],
    candidates: usize,
    base_seed: u64,
) -> Result<SchemeApproximationComparison, String> {
    if input_width == 0 || output_width == 0 {
        return Err("Target dimensions must be non-zero.".to_string());
    }
    if target.len() != input_width.saturating_mul(output_width) {
        return Err(format!(
            "Target length {} does not match {}x{}.",
            target.len(),
            input_width,
            output_width
        ));
    }
    let candidates = candidates.max(1);

    let mut reports = Vec::new();
    for scheme in [
        WeightScheme::BalancedTernary,
        WeightScheme::Bipolar,
        WeightScheme::Quinary,
    ] {
        let report = approximate_target_with_seed_search(
            input_width,
            output_width,
            target,
            scheme,
            base_seed,
            candidates,
        )?;
        reports.push(ApproximationCandidateReport {
            name: format!("PRNG integer scheme: {}", scheme.label()),
            seed_payload_bytes: report.seed_payload_bytes,
            dense_f32_payload_bytes: report.dense_f32_payload_bytes,
            candidates_evaluated: report.candidates_evaluated,
            initial_mean_squared_error: report.initial_mean_squared_error,
            best_mean_squared_error: report.best_mean_squared_error,
            best_seed: report.best_seed,
        });
    }

    let block_len = (output_width * 2)
        .max(8)
        .min(input_width.saturating_mul(output_width).max(1));
    for (affine, name) in [
        (
            false,
            format!("PRNG block-scaled quinary (block={block_len})"),
        ),
        (
            true,
            format!("PRNG block-scaled affine quinary (block={block_len})"),
        ),
    ] {
        let mut block_rng = SplitMix64::new(base_seed);
        let mut best_seed = block_rng.next();
        let mut best_mse = block_scaled_mse(
            input_width,
            output_width,
            best_seed,
            WeightScheme::Quinary,
            block_len,
            affine,
            target,
        );
        let initial_mse = best_mse;
        let mut evaluated = 1usize;
        while evaluated < candidates {
            let seed = block_rng.next();
            let mse = block_scaled_mse(
                input_width,
                output_width,
                seed,
                WeightScheme::Quinary,
                block_len,
                affine,
                target,
            );
            if mse < best_mse {
                best_mse = mse;
                best_seed = seed;
            }
            evaluated += 1;
        }
        reports.push(ApproximationCandidateReport {
            name,
            seed_payload_bytes: 8,
            dense_f32_payload_bytes: input_width * output_width * std::mem::size_of::<f32>(),
            candidates_evaluated: evaluated,
            initial_mean_squared_error: initial_mse,
            best_mean_squared_error: best_mse,
            best_seed,
        });
    }

    let hyper = approximate_target_with_hypernetwork_search(
        input_width,
        output_width,
        8,
        target,
        base_seed,
        candidates,
    )?;
    reports.push(ApproximationCandidateReport {
        name: "Coordinate hypernetwork (hidden=8, row/col/bias)".to_string(),
        seed_payload_bytes: hyper.seed_payload_bytes,
        dense_f32_payload_bytes: hyper.dense_f32_payload_bytes,
        candidates_evaluated: hyper.candidates_evaluated,
        initial_mean_squared_error: hyper.initial_mean_squared_error,
        best_mean_squared_error: hyper.best_mean_squared_error,
        best_seed: hyper.best_seed,
    });

    let hyper_product = approximate_target_with_hypernetwork_search_with_features(
        input_width,
        output_width,
        8,
        HypernetworkCoordinateFeatures::RowColBiasProduct,
        target,
        base_seed,
        candidates,
    )?;
    reports.push(ApproximationCandidateReport {
        name: "Coordinate hypernetwork (hidden=8, row/col/row*col/bias)".to_string(),
        seed_payload_bytes: hyper_product.seed_payload_bytes,
        dense_f32_payload_bytes: hyper_product.dense_f32_payload_bytes,
        candidates_evaluated: hyper_product.candidates_evaluated,
        initial_mean_squared_error: hyper_product.initial_mean_squared_error,
        best_mean_squared_error: hyper_product.best_mean_squared_error,
        best_seed: hyper_product.best_seed,
    });

    Ok(SchemeApproximationComparison {
        input_width,
        output_width,
        candidates_per_scheme: candidates,
        reports,
    })
}

/// Compare seed-search approximation across procedural generation families on one fixed target.
///
/// Bounded deterministic demo: same target, same candidate budget, different
/// seed-reconstructable generators. Reports MSE/payload trade-offs, not model quality.
pub fn run_approximation_scheme_comparison() -> Result<SchemeApproximationComparison, String> {
    let input_width = 16_usize;
    let output_width = 12_usize;
    let candidates = 128_usize;
    let mut rng = SplitMix64::new(0xA771_0000_0000_0001);
    let target = (0..input_width * output_width)
        .map(|_| ((rng.next() % 2001) as f32 / 1000.0) - 1.0)
        .collect::<Vec<_>>();
    compare_approximation_schemes_for_target(
        input_width,
        output_width,
        &target,
        candidates,
        0x5EED_0000_0000_0001,
    )
}

fn block_scaled_mse(
    input_width: usize,
    output_width: usize,
    seed: u64,
    base: WeightScheme,
    block_len: usize,
    affine: bool,
    target: &[f32],
) -> f32 {
    let recipe = if affine {
        BlockScaledRecipe::new_affine(input_width, output_width, seed, base, block_len)
    } else {
        BlockScaledRecipe::new(input_width, output_width, seed, base, block_len)
    };
    let mut total = 0.0_f32;
    for (index, target_value) in target.iter().copied().enumerate() {
        let diff = recipe.weight_at_index_f32(index) - target_value;
        total += diff * diff;
    }
    total / target.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_weights_are_deterministic_and_match_materialized_matrix() {
        let layer = SeededTernaryLinear::new(7, 5, 42);
        let input = [0.25, -0.5, 1.0, 0.0, 0.75, -0.2, 0.1];
        let generated = layer.forward(&input).unwrap();
        let materialized = layer.materialize_f32();
        let mut expected = vec![0.0_f32; layer.output_width];
        for (row, value) in input.into_iter().enumerate() {
            for (column, output) in expected.iter_mut().enumerate() {
                *output += value * materialized[row * layer.output_width + column];
            }
        }
        assert_eq!(generated, expected);
        assert_eq!(generated, layer.forward(&input).unwrap());
    }

    #[test]
    fn packed_ternary_round_trips_complete_and_partial_groups() {
        for weight_count in [1, 4, 5, 6, 17, 128] {
            let packed = pack_seeded_ternary(42, weight_count);
            assert_eq!(packed.len(), weight_count.div_ceil(5));
            for index in 0..weight_count {
                assert_eq!(
                    unpack_trit(&packed, index).unwrap(),
                    ternary_weight(42, index)
                );
            }
        }
    }

    #[test]
    fn procedural_payload_does_not_include_a_dense_matrix() {
        let layer = SeededTernaryLinear::new(256, 192, 42);
        assert_eq!(layer.parameter_bytes(), 8);
        assert_eq!(layer.dense_f32_weight_bytes(), 256 * 192 * 4);
    }

    #[test]
    fn xor_trainer_reports_seed_only_parameters_and_bounded_search() {
        let report = train_xor_with_seed_search();
        let repeated = train_xor_with_seed_search();
        assert_eq!(report.search_seed, 0x0bad_f00d_51ed_1234);
        assert_eq!(report.best_seeds, repeated.best_seeds);
        assert_eq!(
            report.best_loss_by_generation,
            repeated.best_loss_by_generation
        );
        assert_eq!(report.final_loss, repeated.final_loss);
        assert_eq!(report.seed_count, 3);
        assert_eq!(report.seed_payload_bytes, 24);
        assert_eq!(report.expanded_weight_count, 24);
        assert!(report.generations <= 80);
        assert_eq!(report.best_loss_by_generation.len(), report.generations);
        assert!(report
            .best_loss_by_generation
            .windows(2)
            .all(|pair| pair[1] <= pair[0]));
        assert!(report.candidate_evaluations >= 48);
        assert!((0.0..=100.0).contains(&report.final_accuracy_percent));
    }

    #[test]
    fn benchmark_procedural_and_dense_paths_produce_identical_results() {
        let report = run_weight_benchmark().unwrap();
        assert_eq!(report.generated_weight_count, 256 * 192);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(
            report.packed_ternary_weight_bytes,
            (256 * 192_usize).div_ceil(5)
        );
        assert_eq!(report.maximum_output_difference, 0.0);
        assert_eq!(report.maximum_packed_output_difference, 0.0);
    }

    #[test]
    fn rng_produces_different_states_and_index_is_bounded() {
        let mut rng = SplitMix64::new(7);
        let first = rng.next();
        let second = rng.next();
        assert_ne!(first, second);
        assert!(rng.index(5) < 5);
    }

    #[test]
    fn scheme_generation_is_deterministic_and_in_range() {
        for scheme in WeightScheme::ALL {
            for seed in [0_u64, 1, 42, 0xDEAD_BEEF] {
                for index in 0..512_usize {
                    let a = scheme.generate(seed, index);
                    let b = scheme.generate(seed, index);
                    assert_eq!(a, b, "{scheme:?} must be deterministic");
                    match scheme {
                        WeightScheme::BalancedTernary => assert!((-1..=1).contains(&a)),
                        WeightScheme::Bipolar => assert!(a == -1 || a == 1),
                        WeightScheme::Quinary => assert!((-2..=2).contains(&a)),
                    }
                }
            }
        }
    }

    #[test]
    fn packed_round_trip_works_for_all_schemes_and_lengths() {
        for scheme in WeightScheme::ALL {
            for weight_count in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 64, 127, 128] {
                let packed = pack_scheme_weights(99, weight_count, scheme);
                assert_eq!(packed.len(), packed_len(weight_count, scheme));
                for index in 0..weight_count {
                    let expected = scheme.generate(99, index);
                    let decoded = unpack_scheme_weight(&packed, index, scheme).unwrap();
                    assert_eq!(
                        decoded, expected,
                        "scheme={scheme:?} weight_count={weight_count} index={index}"
                    );
                }
            }
        }
    }

    #[test]
    fn procedural_recipe_row_block_materialization_matches_full_matrix() {
        let recipe = ProceduralTensorRecipe::new(17, 13, 0x1234_5678, WeightScheme::Quinary);
        let full = recipe.materialize_f32();
        for row_block in [1, 2, 3, 8, 17, 99] {
            let mut reconstructed = Vec::new();
            let mut row_start = 0;
            while row_start < recipe.input_width {
                let rows = row_block.min(recipe.input_width - row_start);
                reconstructed.extend(recipe.materialize_row_block_f32(row_start, rows));
                row_start += rows;
            }
            assert_eq!(
                reconstructed, full,
                "row block {row_block} should reconstruct the full tensor"
            );
        }
    }

    #[test]
    fn forward_row_blocked_matches_on_the_fly_for_all_schemes() {
        for scheme in WeightScheme::ALL {
            let recipe = ProceduralTensorRecipe::new(33, 17, 0xBADC_0FFE, scheme);
            let input = (0..recipe.input_width)
                .map(|index| ((index as f32) * 0.01) - 0.16)
                .collect::<Vec<_>>();
            let on_the_fly = recipe.forward(&input).unwrap();
            let packed = pack_scheme_weights(recipe.seed, recipe.weight_count(), scheme);
            let packed_out = recipe.forward_packed(&input, &packed).unwrap();
            for row_block in [1, 2, 7, 32, 33] {
                let blocked = recipe.forward_row_blocked(&input, row_block).unwrap();
                assert_eq!(blocked.len(), recipe.output_width);
                let max_diff = blocked
                    .iter()
                    .zip(&on_the_fly)
                    .map(|(l, r)| (l - r).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff <= 1e-6,
                    "scheme={scheme:?} row_block={row_block} max_diff={max_diff}"
                );
            }
            let packed_diff = packed_out
                .iter()
                .zip(&on_the_fly)
                .map(|(l, r)| (l - r).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                packed_diff <= 1e-6,
                "scheme={scheme:?} packed diff {packed_diff}"
            );
        }
    }

    #[test]
    fn reconstruction_tradeoff_benchmark_reports_bounded_memory_and_exactness() {
        let report =
            run_reconstruction_tradeoff_benchmark(64, 48, 8, WeightScheme::BalancedTernary)
                .unwrap();
        assert_eq!(report.weight_count, 64 * 48);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(report.packed_payload_bytes, (64 * 48_usize).div_ceil(5));
        assert_eq!(report.dense_f32_payload_bytes, 64 * 48 * 4);
        assert_eq!(report.row_block_payload_bytes, 8 * 48 * 4);
        assert!(report.row_block_payload_bytes < report.dense_f32_payload_bytes);
        assert_eq!(report.maximum_on_the_fly_difference, 0.0);
        assert_eq!(report.maximum_packed_difference, 0.0);
        assert_eq!(report.maximum_row_block_difference, 0.0);
    }

    #[test]
    fn readout_reconstruction_benchmark_matches_all_modes() {
        let report = run_readout_reconstruction_benchmark(4, 8, 3, 5).unwrap();
        assert_eq!(report.context_buckets, 4);
        assert_eq!(report.vocabulary_size, 8);
        assert_eq!(report.rank, 3);
        assert_eq!(report.weight_count, 4 * 8 * 3);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(report.packed_payload_bytes, (4usize * 8 * 3).div_ceil(5));
        assert_eq!(report.dense_f32_payload_bytes, 4 * 8 * 3 * 4);
        assert_eq!(report.row_block, 5);
        assert_eq!(report.row_block_payload_bytes, 5 * 3 * 4);
        assert_eq!(report.maximum_on_the_fly_difference, 0.0);
        assert_eq!(report.maximum_packed_difference, 0.0);
        assert_eq!(report.maximum_row_block_difference, 0.0);
    }

    #[test]
    fn scheme_comparison_covers_all_schemes_and_reports_payloads() {
        let report = run_scheme_comparison(32, 24).unwrap();
        assert_eq!(report.schemes.len(), 3);
        let names = report
            .schemes
            .iter()
            .map(|entry| entry.scheme)
            .collect::<Vec<_>>();
        assert_eq!(names, WeightScheme::ALL.to_vec());
        for entry in &report.schemes {
            assert_eq!(entry.weight_count, 32 * 24);
            assert_eq!(entry.seed_payload_bytes, 8);
            assert_eq!(entry.dense_f32_payload_bytes, 32 * 24 * 4);
            assert!(entry.packed_payload_bytes < entry.dense_f32_payload_bytes);
            assert_eq!(entry.maximum_packed_difference, 0.0);
            assert_eq!(entry.maximum_on_the_fly_difference, 0.0);
            let expected_packed = packed_len(entry.weight_count, entry.scheme);
            assert_eq!(entry.packed_payload_bytes, expected_packed);
        }
        // Bipolar packs 8 per byte, ternary 5, quinary 3.
        assert_eq!(report.schemes[0].packed_bits_per_weight, 1.6);
        assert_eq!(report.schemes[1].packed_bits_per_weight, 1.0);
        assert!((report.schemes[2].packed_bits_per_weight - (8.0 / 3.0)).abs() < 0.001);
    }

    #[test]
    fn recipe_seed_is_the_only_persistent_weight_payload() {
        let recipe = ProceduralTensorRecipe::new(128, 64, 7, WeightScheme::Bipolar);
        assert_eq!(recipe.seed_payload_bytes(), 8);
        assert_eq!(recipe.dense_f32_weight_bytes(), 128 * 64 * 4);
        assert_eq!(recipe.packed_weight_bytes(), (128usize * 64).div_ceil(8));
        // Reconstructing a row does not imply storing the full matrix.
        let row = recipe.reconstruct_row(3);
        assert_eq!(row.len(), 64);
        assert!(row.iter().all(|value| *value == -1.0 || *value == 1.0));
    }

    #[test]
    fn row_block_budget_planner_clamps_to_safe_bounds() {
        // 16 columns * 4 bytes = 64 bytes per row.
        assert_eq!(plan_row_block_for_budget(10, 16, 0), 1);
        assert_eq!(plan_row_block_for_budget(10, 16, 1), 1);
        assert_eq!(plan_row_block_for_budget(10, 16, 64), 1);
        assert_eq!(plan_row_block_for_budget(10, 16, 65), 1);
        assert_eq!(plan_row_block_for_budget(10, 16, 128), 2);
        assert_eq!(plan_row_block_for_budget(10, 16, 640), 10);
        assert_eq!(plan_row_block_for_budget(10, 16, 10_000), 10);
        // Zero-width shapes still return a safe minimum.
        assert_eq!(plan_row_block_for_budget(0, 16, 1024), 1);
        assert_eq!(plan_row_block_for_budget(8, 0, 1024), 8);
    }

    #[test]
    fn reconstruction_plan_captures_seed_vs_transient_tradeoff() {
        let recipe = ProceduralTensorRecipe::ternary(128, 64, 42);
        let minimal = ReconstructionPlan::minimal_transient(recipe);
        let full = ReconstructionPlan::full_materialization(recipe);
        let budgeted = ReconstructionPlan::for_budget(recipe, 1024);

        assert_eq!(minimal.persistent_seed_bytes, 8);
        assert_eq!(full.persistent_seed_bytes, 8);
        assert_eq!(budgeted.persistent_seed_bytes, 8);

        assert_eq!(minimal.row_block, 1);
        assert_eq!(minimal.transient_f32_bytes, 64 * 4);
        assert_eq!(minimal.row_block_count, 128);

        assert_eq!(full.row_block, 128);
        assert_eq!(full.transient_f32_bytes, 128 * 64 * 4);
        assert_eq!(full.row_block_count, 1);

        // 1024 bytes / (64 * 4 bytes per row) = 4 rows.
        assert_eq!(budgeted.row_block, 4);
        assert_eq!(budgeted.transient_f32_bytes, 4 * 64 * 4);
        assert_eq!(budgeted.row_block_count, 32);

        assert!(minimal.transient_f32_bytes < budgeted.transient_f32_bytes);
        assert!(budgeted.transient_f32_bytes < full.transient_f32_bytes);
        assert_eq!(
            budgeted.persistent_packed_bytes,
            (128usize * 64).div_ceil(5)
        );
        assert_eq!(budgeted.dense_f32_bytes, 128 * 64 * 4);
    }

    #[test]
    fn readout_reconstruction_plan_uses_readout_shape_and_seed_payload() {
        let recipe = ReadoutTensorRecipe::new(99, 8, 32, 4);
        let plan = ReconstructionPlan::for_readout(recipe, 256);
        // rows = context_buckets * vocab = 256, cols = rank = 4, bytes_per_row = 16
        assert_eq!(plan.input_width, 256);
        assert_eq!(plan.output_width, 4);
        assert_eq!(plan.row_block, 16); // 256 / 16
        assert_eq!(plan.transient_f32_bytes, 16 * 4 * 4);
        assert_eq!(plan.persistent_seed_bytes, 8);
        assert_eq!(plan.dense_f32_bytes, 8 * 32 * 4 * 4);
        assert_eq!(plan.persistent_packed_bytes, (8usize * 32 * 4).div_ceil(5));
    }

    #[test]
    fn budget_planned_row_block_forward_matches_full_reconstruction() {
        let recipe = ProceduralTensorRecipe::ternary(53, 29, 0x1234);
        let input = (0..53).map(|i| (i as f32 * 0.03) - 0.7).collect::<Vec<_>>();
        let full = recipe.forward(&input).unwrap();
        for budget in [0, 1, 32, 128, 512, 10_000] {
            let row_block =
                plan_row_block_for_budget(recipe.input_width, recipe.output_width, budget);
            let blocked = recipe.forward_row_blocked(&input, row_block).unwrap();
            let max_diff = blocked
                .iter()
                .zip(&full)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(max_diff, 0.0, "budget={budget} row_block={row_block}");
        }
    }

    #[test]
    fn decode_mixed_matches_generate_and_legacy_ternary_formula() {
        for scheme in WeightScheme::ALL {
            for seed in [0_u64, 1, 42, 0xDEAD_BEEF, 0x5eed_cafe_77aa_1234] {
                for index in 0..256_usize {
                    let key = seed ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mixed = mix64(key);
                    assert_eq!(
                        scheme.decode_mixed(mixed),
                        scheme.generate(seed, index),
                        "scheme={scheme:?} seed={seed} index={index}"
                    );
                }
            }
        }

        // The readout path uses a custom 4D key, then mix64, then balanced-ternary decode.
        let seed = 99_u64;
        let context = 7_usize;
        let output = 3_usize;
        let basis = 5_usize;
        let key = seed
            ^ (context as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (output as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (basis as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        let legacy = (mix64(key) % 3) as i8 - 1;
        assert_eq!(
            WeightScheme::BalancedTernary.decode_mixed(mix64(key)),
            legacy
        );
    }

    #[test]
    fn seeded_tanh_rnn_base_weight_matches_legacy_formula() {
        let seed = 0x1234_5678_u64;
        let salt = TANH_RNN_INPUT_GENERATOR_SALT;
        for index in 0..256_usize {
            let value = seeded_tanh_rnn_base_weight(seed, index, salt);
            let legacy = ((mix64(seed ^ salt ^ index as u64) % 2001) as f32 / 1000.0 - 1.0) * 0.08;
            assert_eq!(value.to_bits(), legacy.to_bits(), "index={index}");
            assert!((-0.08..=0.08).contains(&value));
        }
        // Different salt => different values (sanity check).
        let a = seeded_tanh_rnn_base_weight(seed, 7, TANH_RNN_INPUT_GENERATOR_SALT);
        let b = seeded_tanh_rnn_base_weight(seed, 7, TANH_RNN_RECURRENT_GENERATOR_SALT);
        assert_ne!(a.to_bits(), b.to_bits());
    }

    #[test]
    fn readout_tensor_recipe_matches_training_key_formula() {
        let recipe = ReadoutTensorRecipe::new(0x5eed_cafe_77aa_1234, 16, 32, 4);
        assert_eq!(recipe.weight_count(), 16 * 32 * 4);
        assert_eq!(recipe.seed_payload_bytes(), 8);
        assert_eq!(recipe.dense_f32_equivalent_bytes(), 16 * 32 * 4 * 4);
        assert_eq!(
            recipe.packed_ternary_bytes(),
            (16usize * 32 * 4).div_ceil(5)
        );

        for context in 0..4_usize {
            for output in 0..6_usize {
                for basis in 0..4_usize {
                    let key = recipe.seed
                        ^ (context as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ (output as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                        ^ (basis as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
                    let legacy = (mix64(key) % 3) as i8 - 1;
                    assert_eq!(recipe.weight_at(context, output, basis), legacy);
                }
            }
        }
    }

    #[test]
    fn reconstruction_manifest_describes_live_readout_tensors() {
        let seed = 0x1234_5678_9abc_def0_u64;
        let context_buckets = 8_usize;
        let vocab = 32_usize;
        let rank = 4_usize;
        let hidden_dim = 16_usize;
        let manifest = ProceduralReconstructionManifest::for_readout_model(
            seed,
            context_buckets,
            vocab,
            rank,
            hidden_dim,
        );

        assert_eq!(
            manifest.schema_version,
            ProceduralReconstructionManifest::SCHEMA_VERSION
        );
        assert_eq!(manifest.entries.len(), 2);
        assert_eq!(manifest.entries[0].name, "readout_basis");
        assert_eq!(manifest.entries[1].name, "hidden_to_basis_projection");

        let readout = ReadoutTensorRecipe::new(seed, context_buckets, vocab, rank);
        let projection =
            ReadoutTensorRecipe::new(seed ^ RNN_PROJECTION_SEED_SALT, hidden_dim, rank, 1);
        assert_eq!(
            manifest.entries[0].kind,
            ProceduralTensorKind::Readout(readout)
        );
        assert_eq!(
            manifest.entries[1].kind,
            ProceduralTensorKind::Readout(projection)
        );

        // The projection uses the same generated_trit key formula as training:
        // generated_trit(model.seed ^ RNN_PROJECTION_SEED_SALT, unit, basis, 0)
        for unit in 0..hidden_dim {
            for basis in 0..rank {
                let key = (seed ^ RNN_PROJECTION_SEED_SALT)
                    ^ (unit as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ (basis as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                    ^ (0_u64).wrapping_mul(0x94d0_49bb_1331_11eb);
                let legacy = (mix64(key) % 3) as i8 - 1;
                assert_eq!(projection.weight_at(unit, basis, 0), legacy);
            }
        }

        let expected_readout_weights = context_buckets * vocab * rank;
        let expected_projection_weights = hidden_dim * rank;
        assert_eq!(
            manifest.total_logical_weight_count(),
            expected_readout_weights + expected_projection_weights
        );
        assert_eq!(manifest.entries[0].stored_seed_bytes, 8);
        assert_eq!(manifest.entries[1].stored_seed_bytes, 0); // same model seed; salt is a code constant
        assert_eq!(manifest.total_seed_payload_bytes(), 8);
        assert_eq!(
            manifest.total_dense_f32_equivalent_bytes(),
            (expected_readout_weights + expected_projection_weights) * 4
        );
        assert_eq!(
            manifest.total_packed_bytes(),
            expected_readout_weights.div_ceil(5) + expected_projection_weights.div_ceil(5)
        );
        assert!(manifest.total_seed_payload_bytes() < manifest.total_packed_bytes());
        assert!(manifest.total_packed_bytes() < manifest.total_dense_f32_equivalent_bytes());

        let non_recurrent = ProceduralReconstructionManifest::for_readout_model(
            seed,
            context_buckets,
            vocab,
            rank,
            0,
        );
        assert_eq!(non_recurrent.entries.len(), 1);
        assert_eq!(non_recurrent.entries[0].name, "readout_basis");
        assert_eq!(non_recurrent.total_seed_payload_bytes(), 8);
    }

    #[test]
    fn manifest_can_include_seeded_tanh_rnn_base_matrices() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        let before = manifest.entries.len();
        let before_manifest_seed_bytes = manifest.total_seed_payload_bytes();
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        assert_eq!(manifest.entries.len(), before + 2);
        let input = &manifest.entries[before];
        let recurrent = &manifest.entries[before + 1];
        assert_eq!(input.name, "recurrent.main.input_base");
        assert_eq!(recurrent.name, "recurrent.main.recurrent_base");
        assert_eq!(
            input.kind,
            ProceduralTensorKind::SeededTanhRnnBase {
                seed: 99,
                salt: TANH_RNN_INPUT_GENERATOR_SALT,
                rows: 8,
                cols: 6,
                stored_seed_bytes: 8,
            }
        );
        assert_eq!(
            recurrent.kind,
            ProceduralTensorKind::SeededTanhRnnBase {
                seed: 99,
                salt: TANH_RNN_RECURRENT_GENERATOR_SALT,
                rows: 8,
                cols: 8,
                stored_seed_bytes: 0,
            }
        );
        assert_eq!(input.kind.logical_weight_count(), 8 * 6);
        assert_eq!(recurrent.kind.logical_weight_count(), 8 * 8);
        assert_eq!(input.kind.dense_f32_equivalent_bytes(), 8 * 6 * 4);
        assert_eq!(input.kind.seed_payload_bytes(), 8);
        assert_eq!(recurrent.kind.seed_payload_bytes(), 0);
        // Continuous bases have no ternary packed form.
        assert_eq!(
            input.kind.packed_bytes(),
            input.kind.dense_f32_equivalent_bytes()
        );
        // Total seed payload counts the shared layer seed once.
        assert_eq!(
            manifest.total_seed_payload_bytes(),
            before_manifest_seed_bytes + 8
        );

        let value = input.kind.seeded_tanh_rnn_base_weight_at(3).unwrap();
        let expected = seeded_tanh_rnn_base_weight(99, 3, TANH_RNN_INPUT_GENERATOR_SALT);
        assert_eq!(value.to_bits(), expected.to_bits());
        assert!(
            ProceduralTensorKind::Linear(ProceduralTensorRecipe::ternary(2, 2, 1))
                .seeded_tanh_rnn_base_weight_at(0)
                .is_none()
        );
    }

    #[test]
    fn readout_tensor_pack_round_trips_canonical_flat_index() {
        let recipe = ReadoutTensorRecipe::new(0xA11C_E5EE_D000_1234, 5, 7, 3);
        let packed = recipe.pack_ternary();
        assert_eq!(packed.len(), recipe.weight_count().div_ceil(5));

        for index in 0..recipe.weight_count() {
            let (context, output, basis) = recipe.coords_from_flat_index(index);
            let expected = recipe.weight_at(context, output, basis);
            assert_eq!(recipe.weight_at_flat_index(index), expected);
            assert_eq!(
                unpack_trit(&packed, index).unwrap(),
                expected,
                "index={index} context={context} output={output} basis={basis}"
            );
        }

        // A different seed should produce a different packed payload (with overwhelming probability).
        let other = ReadoutTensorRecipe::new(1, 5, 7, 3).pack_ternary();
        assert_ne!(packed, other);
    }

    #[test]
    fn seed_approximation_search_is_deterministic_and_improves_or_matches() {
        let mut rng = SplitMix64::new(123);
        let target = (0..6 * 5)
            .map(|_| ((rng.next() % 2001) as f32 / 1000.0) - 1.0)
            .collect::<Vec<_>>();
        let report =
            approximate_target_with_seed_search(6, 5, &target, WeightScheme::Quinary, 999, 128)
                .unwrap();
        let again =
            approximate_target_with_seed_search(6, 5, &target, WeightScheme::Quinary, 999, 128)
                .unwrap();
        assert_eq!(report.best_seed, again.best_seed);
        assert_eq!(
            report.best_mean_squared_error.to_bits(),
            again.best_mean_squared_error.to_bits()
        );
        assert_eq!(report.candidates_evaluated, 128);
        assert!(report.best_mean_squared_error <= report.initial_mean_squared_error);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(report.dense_f32_payload_bytes, 6 * 5 * 4);

        let recipe = ProceduralTensorRecipe::new(6, 5, report.best_seed, WeightScheme::Quinary);
        let mut total = 0.0_f32;
        for (index, target_value) in target.iter().copied().enumerate() {
            let diff = recipe.weight_at_index(index) as f32 - target_value;
            total += diff * diff;
        }
        let mse = total / target.len() as f32;
        assert_eq!(mse.to_bits(), report.best_mean_squared_error.to_bits());
    }

    #[test]
    fn seed_approximation_demo_is_bounded_and_deterministic() {
        let report = run_seed_approximation_demo().unwrap();
        let again = run_seed_approximation_demo().unwrap();
        assert_eq!(report.best_seed, again.best_seed);
        assert_eq!(report.candidates_evaluated, 256);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(report.dense_f32_payload_bytes, 16 * 12 * 4);
        assert!(report.best_mean_squared_error <= report.initial_mean_squared_error);
    }

    #[test]
    fn hypernetwork_recipe_is_deterministic_and_bounded() {
        let recipe = HypernetworkRecipe::new(8, 6, 0x1234, 4);
        let a = recipe.materialize_f32();
        let b = recipe.materialize_f32();
        assert_eq!(a, b);
        assert_eq!(a.len(), 8 * 6);
        assert!(a
            .iter()
            .all(|value| value.is_finite() && *value >= -1.0 && *value <= 1.0));
        assert_eq!(recipe.seed_payload_bytes(), 8);
        assert_eq!(recipe.generator_parameter_count(), 4 * 5 + 1);
        assert_eq!(recipe.dense_f32_weight_bytes(), 8 * 6 * 4);

        let input = (0..8)
            .map(|index| (index as f32 * 0.1) - 0.35)
            .collect::<Vec<_>>();
        let forward = recipe.forward(&input).unwrap();
        let mut dense = vec![0.0_f32; 6];
        for row in 0..8 {
            for col in 0..6 {
                dense[col] += input[row] * a[row * 6 + col];
            }
        }
        let max_diff = forward
            .iter()
            .zip(&dense)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-6, "max_diff={max_diff}");
    }

    #[test]
    fn hypernetwork_approximation_search_is_deterministic() {
        let mut rng = SplitMix64::new(123);
        let target = (0..6 * 5)
            .map(|_| ((rng.next() % 2001) as f32 / 1000.0) - 1.0)
            .collect::<Vec<_>>();
        let report =
            approximate_target_with_hypernetwork_search(6, 5, 4, &target, 999, 64).unwrap();
        let again = approximate_target_with_hypernetwork_search(6, 5, 4, &target, 999, 64).unwrap();
        assert_eq!(report.best_seed, again.best_seed);
        assert_eq!(
            report.best_mean_squared_error.to_bits(),
            again.best_mean_squared_error.to_bits()
        );
        assert_eq!(report.candidates_evaluated, 64);
        assert_eq!(report.generator_parameter_count, 4 * 5 + 1);
        assert!(report.best_mean_squared_error <= report.initial_mean_squared_error);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(report.dense_f32_payload_bytes, 6 * 5 * 4);
    }

    #[test]
    fn manifest_can_describe_hypernetwork_recipe() {
        let recipe = HypernetworkRecipe::new(16, 8, 77, 4);
        let mut manifest =
            ProceduralReconstructionManifest::new(vec![ProceduralManifestEntry::new(
                "hyper_layer",
                ProceduralTensorKind::Hypernetwork(recipe),
                recipe.seed_payload_bytes(),
            )]);
        assert_eq!(manifest.entries.len(), 1);
        assert_eq!(manifest.total_seed_payload_bytes(), 8);
        assert_eq!(manifest.total_logical_weight_count(), 16 * 8);
        assert_eq!(manifest.total_dense_f32_equivalent_bytes(), 16 * 8 * 4);
        // No compact ternary codec for hypernetwork; packed == dense equivalent.
        assert_eq!(manifest.total_packed_bytes(), 16 * 8 * 4);

        manifest.push_seeded_tanh_rnn_base("rnn", 5, 4, 4);
        assert_eq!(manifest.entries.len(), 3);
        assert_eq!(manifest.total_seed_payload_bytes(), 16); // hyper seed + one shared tanh base seed
    }

    #[test]
    fn hypernetwork_row_block_matches_full_materialization() {
        let recipe = HypernetworkRecipe::new(9, 7, 0xBEEF, 4);
        let input = (0..9).map(|i| (i as f32 * 0.07) - 0.2).collect::<Vec<_>>();
        let full = recipe.forward(&input).unwrap();
        for row_block in [1, 2, 5, 9, 20] {
            let blocked = recipe.forward_row_blocked(&input, row_block).unwrap();
            let max_diff = blocked
                .iter()
                .zip(&full)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= 1e-5,
                "row_block={row_block} max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn hypernetwork_reconstruction_benchmark_reports_payloads_and_parity() {
        let report = run_hypernetwork_reconstruction_benchmark(16, 12, 4, 5).unwrap();
        assert_eq!(report.input_width, 16);
        assert_eq!(report.output_width, 12);
        assert_eq!(report.generator_hidden_width, 4);
        assert_eq!(report.weight_count, 16 * 12);
        assert_eq!(report.seed_payload_bytes, 8);
        assert_eq!(report.generator_parameter_count, 4 * 5 + 1);
        assert_eq!(report.dense_f32_payload_bytes, 16 * 12 * 4);
        assert_eq!(report.row_block, 5);
        assert_eq!(report.row_block_payload_bytes, 5 * 12 * 4);
        assert_eq!(
            report.coordinate_features,
            HypernetworkCoordinateFeatures::RowColBias
        );
        assert!(report.maximum_on_the_fly_difference <= 1e-5);
        assert!(report.maximum_row_block_difference <= 1e-5);
    }

    #[test]
    fn block_scaled_recipe_is_deterministic_and_seed_only() {
        let recipe = BlockScaledRecipe::new(8, 6, 0x1234, WeightScheme::Quinary, 5);
        let a = recipe.materialize_f32();
        let b = recipe.materialize_f32();
        assert_eq!(a, b);
        assert_eq!(a.len(), 8 * 6);
        assert_eq!(recipe.seed_payload_bytes(), 8);
        assert_eq!(recipe.dense_f32_weight_bytes(), 8 * 6 * 4);

        // Scales are deterministic and in the expected range.
        for index in 0..recipe.weight_count() {
            let value = recipe.weight_at_index_f32(index);
            let base = WeightScheme::Quinary.generate(recipe.seed, index) as f32;
            let ratio = if base == 0.0 { 0.0 } else { value / base };
            if base == 0.0 {
                assert_eq!(value, 0.0);
            } else {
                assert!(ratio >= 0.25 && ratio <= 1.75, "ratio={ratio}");
            }
        }

        let input = (0..8).map(|i| (i as f32 * 0.05) - 0.1).collect::<Vec<_>>();
        let on_the_fly = recipe.forward(&input).unwrap();
        let blocked = recipe.forward_row_blocked(&input, 3).unwrap();
        let mut dense = vec![0.0_f32; 6];
        for row in 0..8 {
            for col in 0..6 {
                dense[col] += input[row] * a[row * 6 + col];
            }
        }
        let max_diff = on_the_fly
            .iter()
            .zip(&dense)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-6, "max_diff={max_diff}");
        let max_block = blocked
            .iter()
            .zip(&dense)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_block <= 1e-6, "max_block={max_block}");

        let manifest = ProceduralReconstructionManifest::new(vec![ProceduralManifestEntry::new(
            "scaled",
            ProceduralTensorKind::BlockScaled(recipe),
            recipe.seed_payload_bytes(),
        )]);
        assert_eq!(manifest.total_seed_payload_bytes(), 8);
        assert_eq!(manifest.total_dense_f32_equivalent_bytes(), 8 * 6 * 4);
    }

    #[test]
    fn block_scaled_affine_recipe_is_seed_only_and_deterministic() {
        let recipe = BlockScaledRecipe::new_affine(8, 6, 0x1234, WeightScheme::Quinary, 5);
        let plain = BlockScaledRecipe::new(8, 6, 0x1234, WeightScheme::Quinary, 5);
        let a = recipe.materialize_f32();
        let b = recipe.materialize_f32();
        assert_eq!(a, b);
        assert_eq!(recipe.seed_payload_bytes(), 8);
        assert!(recipe.affine);
        assert!(!plain.affine);
        // Affine offset should change at least some values.
        assert_ne!(a, plain.materialize_f32());

        let input = (0..8).map(|i| (i as f32 * 0.05) - 0.1).collect::<Vec<_>>();
        let on_the_fly = recipe.forward(&input).unwrap();
        let blocked = recipe.forward_row_blocked(&input, 3).unwrap();
        let mut dense = vec![0.0_f32; 6];
        for row in 0..8 {
            for col in 0..6 {
                dense[col] += input[row] * a[row * 6 + col];
            }
        }
        let max_diff = on_the_fly
            .iter()
            .zip(&dense)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-6);
        let max_block = blocked
            .iter()
            .zip(&dense)
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_block <= 1e-6);
    }

    #[test]
    fn approximation_scheme_comparison_is_deterministic_and_complete() {
        let report = run_approximation_scheme_comparison().unwrap();
        let again = run_approximation_scheme_comparison().unwrap();
        assert_eq!(report.input_width, 16);
        assert_eq!(report.output_width, 12);
        assert_eq!(report.candidates_per_scheme, 128);
        assert_eq!(report.reports.len(), 7); // ternary, bipolar, quinary, block-scaled, block-scaled affine, hypernetwork, hypernetwork-product
        for (a, b) in report.reports.iter().zip(&again.reports) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.best_seed, b.best_seed);
            assert_eq!(
                a.best_mean_squared_error.to_bits(),
                b.best_mean_squared_error.to_bits()
            );
            assert_eq!(a.candidates_evaluated, 128);
            assert_eq!(a.seed_payload_bytes, 8);
            assert_eq!(a.dense_f32_payload_bytes, 16 * 12 * 4);
            assert!(a.best_mean_squared_error <= a.initial_mean_squared_error);
        }
    }

    #[test]
    fn procedural_manifest_validates_schema_and_seed_accounting() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        manifest.validate().unwrap();

        let mut bad = manifest.clone();
        bad.schema_version = 99;
        assert!(bad.validate().is_err());
        assert!(bad.migrate_to_current().is_err());

        let mut old = manifest.clone();
        old.schema_version = 0;
        assert!(old.migrate_to_current().is_err());

        let mut bad_entry = manifest.clone();
        bad_entry.entries[0].stored_seed_bytes = 999;
        assert!(bad_entry.validate().is_err());
    }

    #[test]
    fn procedural_kind_materialize_row_block_matches_shape_and_recipes() {
        let linear = ProceduralTensorKind::Linear(ProceduralTensorRecipe::ternary(4, 3, 9));
        let (rows, width) = linear.reconstruction_shape();
        assert_eq!((rows, width), (4, 3));
        let block = linear.materialize_row_block_f32(1, 2);
        assert_eq!(block.len(), 2 * 3);
        let recipe = ProceduralTensorRecipe::ternary(4, 3, 9);
        assert_eq!(block, recipe.materialize_row_block_f32(1, 2));

        let readout = ProceduralTensorKind::Readout(ReadoutTensorRecipe::new(7, 2, 5, 3));
        let (rows, width) = readout.reconstruction_shape();
        assert_eq!((rows, width), (2, 15)); // (context_buckets, vocab*rank)
        let block = readout.materialize_row_block_f32(1, 1);
        assert_eq!(block.len(), 15);
        assert_eq!(
            block,
            ReadoutTensorRecipe::new(7, 2, 5, 3).materialize_row_block(1, 1)
        );

        let hyper = ProceduralTensorKind::Hypernetwork(HypernetworkRecipe::new(4, 3, 11, 2));
        let block = hyper.materialize_row_block_f32(0, 2);
        assert_eq!(
            block,
            HypernetworkRecipe::new(4, 3, 11, 2).materialize_row_block_f32(0, 2)
        );

        let scaled = ProceduralTensorKind::BlockScaled(BlockScaledRecipe::new(
            4,
            3,
            12,
            WeightScheme::Quinary,
            2,
        ));
        let block = scaled.materialize_row_block_f32(2, 2);
        assert_eq!(
            block,
            BlockScaledRecipe::new(4, 3, 12, WeightScheme::Quinary, 2)
                .materialize_row_block_f32(2, 2)
        );

        let base = ProceduralTensorKind::SeededTanhRnnBase {
            seed: 99,
            salt: TANH_RNN_INPUT_GENERATOR_SALT,
            rows: 3,
            cols: 4,
            stored_seed_bytes: 8,
        };
        let block = base.materialize_row_block_f32(1, 2);
        assert_eq!(block.len(), 8);
        assert_eq!(
            block[0],
            seeded_tanh_rnn_base_weight(99, 4, TANH_RNN_INPUT_GENERATOR_SALT)
        );
        assert_eq!(
            block[7],
            seeded_tanh_rnn_base_weight(99, 11, TANH_RNN_INPUT_GENERATOR_SALT)
        );
    }

    #[test]
    fn manifest_summary_matches_totals() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        let summary = manifest.summary();
        assert_eq!(
            summary.schema_version,
            ProceduralReconstructionManifest::SCHEMA_VERSION
        );
        assert_eq!(summary.entry_count, manifest.entries.len());
        assert_eq!(
            summary.total_seed_payload_bytes,
            manifest.total_seed_payload_bytes()
        );
        assert_eq!(
            summary.total_logical_weight_count,
            manifest.total_logical_weight_count()
        );
        assert_eq!(summary.total_packed_bytes, manifest.total_packed_bytes());
        assert_eq!(
            summary.total_dense_f32_equivalent_bytes,
            manifest.total_dense_f32_equivalent_bytes()
        );
    }

    #[test]
    fn procedural_genome_snapshot_round_trips_and_recomputes_budget_plan() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        let snapshot = ProceduralGenomeSnapshot::new(manifest.clone(), Some(128)).unwrap();
        assert_eq!(snapshot.manifest, manifest);
        assert!(snapshot.budget_plan.is_some());
        let plan = snapshot.budget_plan.as_ref().unwrap();
        assert_eq!(plan.budget_bytes, 128);
        assert_eq!(plan.entries.len(), manifest.entries.len());

        let json = snapshot.to_json().unwrap();
        let back = ProceduralGenomeSnapshot::from_json_compatible(&json).unwrap();
        assert_eq!(back.manifest, manifest);
        assert_eq!(back.budget_plan.unwrap().budget_bytes, 128);
    }

    #[test]
    fn manifest_budget_plan_can_drive_full_row_block_reconstruction() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        manifest.entries.push(ProceduralManifestEntry::new(
            "scaled",
            ProceduralTensorKind::BlockScaled(BlockScaledRecipe::new_affine(
                8,
                6,
                0x1234,
                WeightScheme::Quinary,
                5,
            )),
            8,
        ));
        manifest.entries.push(ProceduralManifestEntry::new(
            "hyper",
            ProceduralTensorKind::Hypernetwork(HypernetworkRecipe::new(8, 6, 77, 4)),
            8,
        ));

        let plan = manifest.plan_for_budget(128);
        for (entry, planned) in manifest.entries.iter().zip(&plan.entries) {
            assert_eq!(planned.kind, entry.kind.kind_label());
            let (rows, width) = entry.kind.reconstruction_shape();
            assert_eq!(planned.row_count, rows);
            assert_eq!(planned.row_width, width);
            let expected_passes = if rows == 0 {
                0
            } else {
                (rows + planned.row_block - 1) / planned.row_block
            };
            assert_eq!(planned.pass_count, expected_passes);

            let mut reconstructed = Vec::with_capacity(rows * width);
            let mut row_start = 0usize;
            let mut passes = 0usize;
            while row_start < rows {
                let row_count = planned.row_block.min(rows - row_start);
                let block = entry.kind.materialize_row_block_f32(row_start, row_count);
                assert_eq!(block.len(), row_count * width);
                reconstructed.extend_from_slice(&block);
                row_start += row_count;
                passes += 1;
            }
            assert_eq!(passes, planned.pass_count);
            assert_eq!(reconstructed.len(), rows * width);

            if rows > 0 && width > 0 {
                let first = entry.kind.materialize_row_block_f32(0, 1);
                assert_eq!(&reconstructed[0..width], &first[..]);
                let last = entry.kind.materialize_row_block_f32(rows - 1, 1);
                assert_eq!(&reconstructed[(rows - 1) * width..], &last[..]);
            }
        }
    }

    #[test]
    fn manifest_budget_plan_covers_all_entries_with_expected_shapes() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        let recipe = BlockScaledRecipe::new_affine(8, 6, 0x1234, WeightScheme::Quinary, 5);
        manifest.entries.push(ProceduralManifestEntry::new(
            "scaled",
            ProceduralTensorKind::BlockScaled(recipe),
            recipe.seed_payload_bytes(),
        ));
        let hyper = HypernetworkRecipe::new(8, 6, 77, 4);
        manifest.entries.push(ProceduralManifestEntry::new(
            "hyper",
            ProceduralTensorKind::Hypernetwork(hyper),
            hyper.seed_payload_bytes(),
        ));

        let plan = manifest.plan_for_budget(256);
        assert_eq!(plan.budget_bytes, 256);
        assert_eq!(plan.entries.len(), manifest.entries.len());
        // readout basis: (context_buckets, vocab*rank) = (4, 16) — matches materialize_row_block
        assert_eq!(plan.entries[0].name, "readout_basis");
        assert_eq!(plan.entries[0].row_count, 4);
        assert_eq!(plan.entries[0].row_width, 16);
        assert!(plan.entries[0].transient_buffer_bytes <= 256);
        assert!(plan.entries[0].transient_buffer_bytes >= 16 * 4);
        // hidden_to_basis_projection is (hidden_dim, rank) = (6, 2)
        let projection = plan
            .entries
            .iter()
            .find(|e| e.name == "hidden_to_basis_projection")
            .unwrap();
        assert_eq!(projection.row_count, 6);
        assert_eq!(projection.row_width, 2);
        // tanh input base: (hidden_dim, input_dim) = (8, 6)
        let input_base = plan
            .entries
            .iter()
            .find(|e| e.name == "recurrent.main.input_base")
            .unwrap();
        assert_eq!(input_base.row_count, 8);
        assert_eq!(input_base.row_width, 6);
        assert!(input_base.transient_buffer_bytes <= 256);
        // max per-entry transient buffer should be bounded by budget (at least one row)
        assert!(plan.max_transient_buffer_bytes() <= 256);
        // total can exceed budget because it's per-entry (independent plans)
        assert!(plan.total_transient_buffer_bytes() >= plan.max_transient_buffer_bytes());
    }

    #[test]
    fn procedural_manifest_json_compatibility_round_trip() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        let json = manifest.to_json().unwrap();
        let back = ProceduralReconstructionManifest::from_json_compatible(&json).unwrap();
        assert_eq!(back, manifest);

        let bad_version = json.replace("\"schema_version\":1", "\"schema_version\":2");
        assert!(ProceduralReconstructionManifest::from_json_compatible(&bad_version).is_err());

        assert!(ProceduralReconstructionManifest::from_json_compatible("not json").is_err());
    }

    #[test]
    fn hypernetwork_coordinate_features_are_selectable_and_manifest_described() {
        let base = HypernetworkRecipe::new(6, 5, 0x99, 4);
        assert_eq!(base.features, HypernetworkCoordinateFeatures::RowColBias);
        assert_eq!(base.generator_parameter_count(), 4 * 5 + 1); // d=3

        let product = HypernetworkRecipe::with_features(
            6,
            5,
            0x99,
            4,
            HypernetworkCoordinateFeatures::RowColBiasProduct,
        );
        assert_eq!(
            product.features,
            HypernetworkCoordinateFeatures::RowColBiasProduct
        );
        assert_eq!(product.generator_parameter_count(), 4 * 6 + 1); // d=4
        assert_eq!(product.seed_payload_bytes(), 8);

        let a = product.materialize_f32();
        let b = product.materialize_f32();
        assert_eq!(a, b);
        assert_ne!(
            a,
            base.materialize_f32(),
            "different feature set should change generated weights"
        );

        let manifest = ProceduralReconstructionManifest::new(vec![ProceduralManifestEntry::new(
            "hyper_product",
            ProceduralTensorKind::Hypernetwork(product),
            product.seed_payload_bytes(),
        )]);
        manifest.validate().unwrap();
        let json = serde_json::to_string(&manifest).unwrap();
        let back: ProceduralReconstructionManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back, manifest);

        // Legacy JSON without `features` should deserialize as RowColBias.
        let legacy = r#"{"input_width":6,"output_width":5,"seed":153,"hidden_width":4}"#;
        let parsed: HypernetworkRecipe = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.features, HypernetworkCoordinateFeatures::RowColBias);
        assert_eq!(parsed, base);
    }

    #[test]
    fn readout_row_block_can_drive_budgeted_context_logits() {
        // Mirrors the training-side budgeted readout evaluation: reconstruct one
        // context row from a row block and compute logits from coefficients.
        let seed = 0x5eed_c0de_u64;
        let context_buckets = 5usize;
        let vocab = 7usize;
        let rank = 3usize;
        let recipe = ReadoutTensorRecipe::new(seed, context_buckets, vocab, rank);
        let coefficients = (0..context_buckets * rank)
            .map(|i| ((i as f32) * 0.01) - 0.03)
            .collect::<Vec<_>>();
        let bias = (0..vocab).map(|i| (i as f32) * 0.001).collect::<Vec<_>>();

        for context in 0..context_buckets {
            let plan = ReconstructionPlan::for_readout_row_block(recipe, 2);
            let block_start = (context / plan.row_block) * plan.row_block;
            let block_count = plan.row_block.min(context_buckets - block_start);
            let block = recipe.materialize_row_block(block_start, block_count);
            let row_in_block = context - block_start;
            let row_offset = row_in_block * recipe.output_width();

            let mut blocked_logits = bias.clone();
            let mut on_the_fly_logits = bias.clone();
            for output in 0..vocab {
                for basis in 0..rank {
                    let weight = block[row_offset + output * rank + basis];
                    blocked_logits[output] += coefficients[context * rank + basis] * weight;
                    let on_the_fly = recipe.weight_at(context, output, basis) as f32;
                    on_the_fly_logits[output] += coefficients[context * rank + basis] * on_the_fly;
                }
            }
            for (l, r) in blocked_logits.iter().zip(&on_the_fly_logits) {
                assert!((l - r).abs() <= 1e-6, "context={context} {l} != {r}");
            }
        }
    }

    #[test]
    fn procedural_manifest_and_recipes_round_trip_through_json() {
        let mut manifest = ProceduralReconstructionManifest::for_readout_model(7, 4, 8, 2, 6);
        manifest.push_seeded_tanh_rnn_base("recurrent.main", 99, 6, 8);
        let recipe = BlockScaledRecipe::new_affine(8, 6, 0x1234, WeightScheme::Quinary, 5);
        manifest.entries.push(ProceduralManifestEntry::new(
            "scaled",
            ProceduralTensorKind::BlockScaled(recipe),
            recipe.seed_payload_bytes(),
        ));
        let hyper = HypernetworkRecipe::new(8, 6, 77, 4);
        manifest.entries.push(ProceduralManifestEntry::new(
            "hyper",
            ProceduralTensorKind::Hypernetwork(hyper),
            hyper.seed_payload_bytes(),
        ));

        let manifest_json = serde_json::to_string(&manifest).unwrap();
        let manifest_back: ProceduralReconstructionManifest =
            serde_json::from_str(&manifest_json).unwrap();
        assert_eq!(manifest_back, manifest);

        let recipe_json = serde_json::to_string(&recipe).unwrap();
        let recipe_back: BlockScaledRecipe = serde_json::from_str(&recipe_json).unwrap();
        assert_eq!(recipe_back, recipe);
        assert_eq!(recipe_back.materialize_f32(), recipe.materialize_f32());

        let plan = ReconstructionPlan::for_budget(ProceduralTensorRecipe::ternary(16, 8, 1), 128);
        let plan_json = serde_json::to_string(&plan).unwrap();
        let plan_back: ReconstructionPlan = serde_json::from_str(&plan_json).unwrap();
        assert_eq!(plan_back, plan);
    }
}
