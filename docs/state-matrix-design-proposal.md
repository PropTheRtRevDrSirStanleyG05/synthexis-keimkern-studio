# Chimera State Matrix: design and implementation

## What it is

The State Matrix is a project-defined recurrence component inside the editable Chimera stack. It is inspired at a high level by matrix-valued and selective-state ideas associated with Mamba 1/2/3, but its equations and implementation are original to this project. It is not a Mamba model, does not claim equation or implementation parity, and uses no pretrained weights, GGUF files, or external inference backend. The Architecture Designer offers the State Matrix as one cooperating Chimera layer.

Chimera remains the cooperating recurrence-layer stack inside the KeimKern procedural core, not a separate model. LIV convolution, TTT-E2E Hidden State, ROSA, Gated DeltaNet, and adapters remain distinct editable components. The design remains procedural-only.

## Implemented recurrence

Let `xₜ ∈ ℝᵐ` be the input at time `t`, and let `d` be the shared hidden width. The implementation bounds `m` and `d` to 1–16 and uses `d` as the square-state width; it does not expose a separate matrix-size, head-count, or convolution-width setting. Every independent sequence starts from a learned initial state `S₀ ∈ ℝᵈˣᵈ`.

Learned affine projections produce key, value, and query vectors with `tanh` activations, plus separate row- and column-retention vectors with `sigmoid` activations:

```text
kₜ = tanh(Wₖ xₜ + bₖ)             vₜ = tanh(Wᵥ xₜ + bᵥ)
qₜ = tanh(Wq xₜ + bq)             rₜ = sigmoid(Wᵣ xₜ + bᵣ)
cₜ = sigmoid(Wc xₜ + bc)          gₜ = sigmoid(wgᵀ xₜ + bg)
```

The input-conditioned gate `gₜ` controls a rank-one write into the retained matrix:

```text
Sₜ[i,j] = rₜ[i] · cₜ[j] · Sₜ₋₁[i,j] + gₜ · vₜ[i] · kₜ[j]
```

The recurrence reads the updated state using the current query and combines that result with a learned input skip path:

```text
uₜ[i] = Σⱼ Sₜ[i,j] · qₜ[j]
yₜ = tanh(Wread uₜ + Wskip xₜ + bout)
```

The implementation in `src/state_matrix.rs` uses deterministic initialization, validates tensor shapes and finite values, resets to the learned `S₀` at each independent sequence, and implements manual backpropagation through time including input gradients. Gradient application clips each parameter update. Finite-difference tests compare analytic gradients for all smooth parameter groups and every input position.

## Integration and checkpoint format

State Matrix is the starter recurrence in `ArchitectureDraft::chimera_starter()` and is represented by `RunnableMixerKind::StateMatrix`. It participates in inference, ordinary training, supported multimodal input, validation, and the bounded support/query meta-gradient trace. The other Chimera components are retained.

Current checkpoints store the mixer discriminator `state_matrix_v1` and component parameters in a separate `state_matrix` payload. The parser rejects unknown mixer kinds and incompatible discriminator/payload combinations.

## Limits and non-claims

This is a small, bounded CPU component, not a canonical reproduction of any paper or evidence of general-purpose language-model capability. It uses one dense square fast-state matrix with shared width at most 16. No pretrained weights or external backend are involved, and GPU training and inference remain deferred. Evaluate it as a project-specific Chimera component, not as equation or implementation parity with an inspiration.

## Verification

The source includes deterministic construction, dimension and shape validation, matrix-state and sequence behavior checks, and finite-difference comparisons for parameter and input gradients. Architecture and training tests cover State Matrix selection and starter composition, ordinary training integration, checkpoint round-trips, incompatible-payload rejection, and rejection of unsupported mixer discriminators. Repository-level results are recorded in `RELEASE-NOTES.md`.
