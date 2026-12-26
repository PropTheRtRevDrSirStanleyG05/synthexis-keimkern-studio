# Procedural seed-weight evolution

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

This note describes the bounded procedural-weight primitives in `src/procedural.rs`.
It is an implementation note for the current CPU prototype, not a claim of
model quality, compression parity with trained quantization methods, or
large-scale deployment readiness.

## Goal

Evolve the project's "Procedural Generative Seed AI" primitives so a weight
tensor can be described as a compact reconstruction recipe instead of a stored
dense matrix:

- **Seed-based weight reconstruction**: a `ProceduralTensorRecipe` stores the
  shape, seed, and generation scheme. The logical tensor is reconstructed
  deterministically from that recipe.
- **PRNG-driven weight generation**: weights are generated from a deterministic
  SplitMix64-style `mix64` hash of `(seed, index)`. The same seed and index
  always produce the same value.
- **Compute-for-memory trade-off**: callers can choose on-the-fly
  regeneration, packed decode, bounded row-block materialization, or full dense
  materialization. Smaller persistent/transient payloads cost more
  reconstruction work.

## Schemes

`WeightScheme` currently supports small integer alphabets that are cheap to
generate and simple to pack:

| Scheme | Values | Packed codec | Nominal packed size |
|---|---:|---|---:|
| `BalancedTernary` | `{-1, 0, +1}` | 5 values per byte (base 3) | 1.6 bits/weight |
| `Bipolar` | `{-1, +1}` | 8 values per byte (1 bit) | 1.0 bit/weight |
| `Quinary` | `{-2, -1, 0, +1, +2}` | 3 values per byte (base 5) | 8/3 bits/weight |

The balanced-ternary codec is the same 5-trits-per-byte encoding used by the
original prototype. Its theoretical entropy is `log2(3) ~= 1.585` bits/weight;
the simple byte codec uses 1.6.

`BlockScaledRecipe` extends this by applying a deterministic per-block PRNG-derived
scale (7 levels, `0.25..1.75`) to a base integer scheme. The optional affine mode
(`new_affine`) also applies a deterministic per-block offset (9 levels, `-0.5..0.5`),
all reconstructed from the same seed (no extra stored payload). Packed integer codecs
apply to the base scheme; the scaled float view is reported as dense-f32 equivalent.

## Reconstruction modes

`ProceduralTensorRecipe` exposes:

- `forward(input)` - regenerate weights on the fly during the multiply. No dense
  matrix is allocated.
- `forward_packed(input, packed)` - decode packed integer weights during the
  multiply.
- `forward_row_blocked(input, row_block)` - materialize only `row_block` rows at
  a time, multiply them, then reuse the buffer for the next block. This is the
  explicit transient-memory knob.
- `materialize_f32()` / `materialize_row_block_f32()` - explicit reconstruction
  helpers for inspection or interop.

`plan_row_block_for_budget(...)` and `ReconstructionPlan` turn that choice into
an explicit plan: persistent seed bytes stay fixed (8 bytes) while the transient
row buffer and reconstruction pass count change with the selected budget.

## Benchmarks

The module keeps the original bounded demos and adds two reports:

- `run_weight_benchmark()` - original procedural-vs-packed-vs-dense ternary
  check (kept for compatibility).
- `run_reconstruction_tradeoff_benchmark(...)` - compares on-the-fly, packed,
  row-block, and dense execution for one recipe and reports payload sizes plus
  max output difference.
- `run_scheme_comparison(...)` - compares all schemes on the same shape.
- `run_readout_reconstruction_benchmark(...)` - same tradeoff for the real 3D
  readout shape (`context_buckets x vocabulary x rank`), using the readout's
  `logit += coeff * feature * trit(context, output, basis)` accumulation.

These are local CPU microbenchmarks. They report selected payload sizes and
output parity, not peak process RAM, allocator overhead, or end-to-end model
quality.

## Hypernetwork (deterministic coordinate-conditioned demo)

`HypernetworkRecipe` is a small CPPN-style hypernetwork: an 8-byte seed
deterministically defines a tiny generator MLP, and that generator maps normalized
coordinates to target-matrix weights. The generator parameters are
themselves PRNG-derived from the seed, so the stored payload stays seed-sized while
the target tensor can be materialized or applied on-the-fly.

Coordinate features and generator width are selectable/manifest-described: `RowColBias`
(default, 3 inputs) or `RowColBiasProduct` (4 inputs, adds row*col interaction). Legacy
JSON without `features` deserializes as `RowColBias`.

This is a bounded demo of hypernetwork-style weight generation / compute-for-memory
trade-off, not a trained meta-learning hypernetwork or a claim of model quality.

`approximate_target_with_hypernetwork_search(...)` /
`run_hypernetwork_approximation_demo()` provide a deterministic seed-search baseline
over hypernetwork seeds against a fixed target matrix.

`run_hypernetwork_reconstruction_benchmark(...)` reports the same on-the-fly vs
row-block vs dense-materialized compute-for-memory trade-off for hypernetwork
generation (local CPU microbenchmark, not peak-RAM/model-quality evidence).

## Seed-approximation demo

`approximate_target_with_seed_search(...)` / `run_seed_approximation_demo()` are
bounded deterministic demos of the "seed-as-weights" idea: search candidate seeds
for a fixed target matrix and report best/initial MSE, seed payload bytes, and
dense-f32 equivalent bytes. This is a measurable compute-for-memory baseline, not
a general training or compression claim.

`run_approximation_scheme_comparison()` runs the same fixed-target search across the
integer schemes, block-scaled/affine quinary, and coordinate hypernetworks (RowColBias and
RowColBiasProduct features), producing a side-by-side MSE/payload report.

The Training Studio "Procedural core" tab exposes these demos as read-only local diagnostics
(approximation comparison + hypernetwork reconstruction benchmark) and shows the per-model
procedural manifest/storage report (seed payload vs dense-equivalent bytes).

`training::probabilities_with_readout_row_block(...)` provides an opt-in diagnostic
reference path that computes readout probabilities by reconstructing the needed
context row block via `ReadoutTensorRecipe` + `ReconstructionPlan` (same math as the
on-the-fly `generated_trit` path; compute-for-memory tradeoff knob).
`training::benchmark_readout_row_block_evaluation(...)` measures the same path over
actual model context buckets (amortizing one reconstructed row block across contexts in
the block) and reports max probability difference vs on-the-fly evaluation.

## Compatibility

- `SeededTernaryLinear`, `pack_seeded_ternary`, and `unpack_trit` remain
  available.
- `mix64` remains the shared deterministic hash used by procedural code and the
  training/readout path.
- Existing ternary generation behavior is preserved (same seed/index mapping).

## Shared decode primitive

`WeightScheme::decode_mixed(mixed)` maps an already-mixed `u64` to a scheme
value. This lets callers that use custom key mixing (for example, the
training readout's 4D `(seed, context, output, basis)` key) share the same
scheme decode rule as 1D recipe reconstruction.

`src/training.rs::generated_trit` now uses
`WeightScheme::BalancedTernary.decode_mixed(mix64(key))`, which is
semantically identical to its previous `(mix64(key) % 3) as i8 - 1` mapping.
The key-mixing formula is unchanged, so existing readout behavior and
checkpoints remain compatible.

## Readout manifest

`ReadoutTensorRecipe` describes the live model's 3D keyed readout tensor
`(context_bucket, output, basis)` using the same key-mixing formula as
`training::generated_trit`.

`ProceduralReconstructionManifest::for_readout_model(...)` records the current
procedural readout set:

- `readout_basis`: `(context_buckets, vocabulary_size, rank)`, seed = model seed.
- `hidden_to_basis_projection` (when `hidden_dim > 0`):
  `(hidden_dim, rank, 1)`, generator seed = `model.seed ^ RNN_PROJECTION_SEED_SALT`
  (0 stored seed bytes; shares the model seed).

The manifest is a versioned planning/audit descriptor (schema v1), not a
checkpoint format. It reports seed payload, logical weight count, packed bytes (ternary codec
where applicable; dense-f32 equivalent for continuous seed-only bases), and dense-f32 equivalent
bytes per tensor and in total. `validate()`, `migrate_to_current()`, and `from_json_compatible()`
form the explicit schema/seed-accounting compatibility boundary (v1 only today; future schema
bumps add stepwise migrations). `plan_for_budget()` emits per-entry row-block
transient-buffer plans (row shape/count/pass/transient bytes) for compute-for-memory budgeting.
`ProceduralGenomeSnapshot` bundles manifest + optional budget plan as a serializable
seed-genome artifact (`from_json_compatible()` recomputes plans from the manifest).

`push_seeded_tanh_rnn_base(...)` can append compact tanh-RNN base-matrix entries
(`input_base` / `recurrent_base`, seed + salt + shape) when a model uses seeded
low-rank projections. The learned low-rank residual factors remain stored/learned
and are intentionally not listed as procedural tensors. `SeededContextModel::procedural_manifest()`
includes these entries for the main mixer and additional layers when present.

`ReconstructionPlan::for_readout(...)` maps the readout tensor to a row-block
plan over `(context_buckets * vocabulary_size) x rank` rows, making the
transient-buffer trade-off explicit for readout-shaped reconstruction.

## Next plausible steps

- Surface `ProceduralStorageReport` (manifest + seed/storage profile totals) and
  the 2D/readout/hypernetwork tradeoff + approximation benchmarks in a read-only
  Training Studio diagnostic once a Rust build is available to validate.
- Extend `BlockScaledRecipe` / manifest with a richer family of seed-derived block
  transforms and evolve schema compatibility rules/versioned migration as formats change
  (keep the seed as the primary payload; no hidden stored scales).
- Extend budgeted readout evaluation beyond the diagnostic `probabilities_with_readout_row_block`
  reference path into a measured/opt-in inference path (behavior-preserving, validated by tests).
- Evolve the hypernetwork recipe into a real model-shaped use site (coordinate features and
  generator width are now selectable/manifest-described in the recipe; seed search exists), only
  where it can be measured without regressing behavior.

## Model-shaped scheme comparisons (diagnostic, read-only)

The fixed 16x12 demo remains available (`run_approximation_scheme_comparison()`), but
the comparison core is now generic: `compare_approximation_schemes_for_target(...)`
compares seven deterministic seed-derived families against an arbitrary target matrix
(integer PRNG schemes, block-scaled/affine quinary, and coordinate hypernetworks with
RowColBias / RowColBiasProduct features).

Training-side model-shaped diagnostics (no training, no checkpoint mutation):

- `compare_model_readout_basis_approximation_schemes(...)` materializes the model's
  actual readout basis target (`generated_trit` values over `context_buckets*vocab*rank`)
  and runs the same 7-family comparison.
- `compare_model_projection_basis_approximation_schemes(...)` does the same for the
  recurrent hidden->basis projection target (`hidden_dim*rank`, seed
  `model.seed ^ RNN_PROJECTION_SEED_SALT`), gated on `hidden_dim > 0`.
- `compare_model_manifest_entry_approximation_schemes(...)` compares a named manifest
  entry by reconstructing its target via `reconstruction_shape()` +
  `materialize_row_block_f32()` (64-row blocks). This covers manifest-described tensors
  including seeded tanh-RNN base entries and hypernetwork-style entries.

The Procedural Core UI exposes these as read-only buttons/reports (readout/projection:
64 candidates; manifest entries: up to 8 entries, 32 candidates each). Reports show
per-family best MSE and payload (dense f32 vs seed bytes). These are bounded local
diagnostics, not training, compression proofs, or quality claims.

`compare_readout_basis_approximation_schemes_json()` serializes a readout comparison
report for inspection. Approximation/report structs used by these comparisons derive
`Serialize,Deserialize` for JSON round-tripping.

## Projection row-block compute-for-memory path (opt-in reference)

The recurrent readout uses a hidden->basis projection (`hidden_dim x rank`) generated
from `model.seed ^ RNN_PROJECTION_SEED_SALT`. New opt-in reference helpers
(`projection_basis_features_on_the_fly`, `projection_basis_features_with_row_block`) compute
the same projection features with either per-trit generation or `ReadoutTensorRecipe`
row-block materialization.

`recurrent_readout_logits_with_projection_row_block(...)` /
`recurrent_probabilities_with_projection_row_block(...)` expose the same recurrent readout
math with projection rows materialized in blocks (diagnostic/reference path; default
inference unchanged).

Benchmarks (local CPU microbenchmarks, not peak-RAM/model-quality evidence):
- `benchmark_projection_basis_row_block(...)` compares projection-feature computation.
- `benchmark_recurrent_projection_row_block_readout(...)` compares end-to-end recurrent
  readout probabilities over selected context buckets (max probability difference reported).
- `predict_next_symbols_with_projection_row_block(...)` and its character/token wrappers
  expose opt-in recurrent prediction with row-block projection reconstruction.
- `generate_text_with_projection_row_block(...)` is an opt-in recurrent generation path;
  `benchmark_recurrent_projection_row_block_generation(...)` compares its sampled output
  with standard generation and reports the bounded row payload and timings.
- `plan_projection_row_block_for_budget(...)` turns a transient byte budget into a row count,
  block count, actual projection payload, dense equivalent, and an explicit `budget_satisfied`
  flag (a sub-row budget cannot be honored). `generate_text_with_projection_memory_budget(...)`
  consumes that plan and returns both the generated text and the selected plan.

The Procedural Core UI exposes projection-feature, recurrent-readout, and recurrent-generation
row-block benchmarks for compatible loaded models. The row-block prediction/generation and
byte-budgeted generation APIs remain opt-in; standard inference and generation are unchanged.
Their principal projection buffer is `row_block * rank * sizeof(f32)`; the budget does not
include hidden activations, recurrent states, logits/probabilities, tokenizer buffers, or other
process memory. If the requested budget is smaller than one row, the planner selects one row and
reports that the budget was not satisfied rather than claiming a hard cap.

## Verification status

These working-branch segments were edited without a local Rust toolchain (`cargo`/`rustc`
not installed in the sandbox). Static Python brace/paren/bracket balance checks and
`git diff --check` passed for modified Rust files, but no `cargo test`/build has been run.
The newest recurrent prediction/generation and byte-budget planning paths have parity/budget
checks in source, but those tests are also unrun. Behavior claims above are based on code
structure and should be treated as unverified until compiled and tested.
