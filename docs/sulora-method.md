# SuLoRA integration: bounded routed output subspaces

SuLoRA is distinct from the project's seeded multi-branch adapter and its MoSLoRA A-W-B adapter. The [ACL 2025 paper](https://aclanthology.org/2025.findings-acl.278/) freezes a low-rank input matrix **A**, partitions columns of **B** into more candidate output subspaces than the LoRA rank, and routes each instance to the top-*r* subspaces using a sequence-level representation.

## What runs in KeimKern Studio

In the Architecture Designer, SuLoRA is a unique editable component that can be placed after any recurrence block. At that boundary it adds a residual to the sequence, and later recurrence layers consume the modified states. The Chimera starter places it after TTT-E2E Hidden State and before ROSA, so both ROSA and Gated DeltaNet run downstream of its output. If SuLoRA follows another post-stack adapter, it remains terminal. The seeded adapter and MoSLoRA remain post-stack.

The clean-room CPU implementation is bounded: rank 1–8, expert count greater than rank and at most 32, alpha 1–16, and hidden width at most 16. It has one deterministic seeded frozen input basis **A** `[rank, hidden_width]`, a trainable output-subspace bank `[expert_count, output_width]`, and a trainable router `[expert_count, hidden_width]`. The output bank starts at zero, so the initial adapter is an exact zero residual.

For a finite non-empty hidden-state sequence `x_t`, it computes `p = softmax(Wq · mean_t(x_t))`, selects the top-*r* experts, and applies:

```text
Δx_t = alpha · Σ(i in top-r) p_i · b_i · (A_i · x_t)
```

Selected probabilities are not renormalized after top-*r* selection. Score ties are resolved by expert index. Ordinary CPU BPTT accumulates SuLoRA gradients across the sequence, updates the output subspaces and router, and propagates its input gradient through the designated recurrence boundary so earlier layers train too. Later recurrence layers see the forward residual. The seeded basis is frozen and excluded from optimizer and TTT trainable-parameter vectors.

The separate bounded support/query TTT-E2E-inspired trace applies SuLoRA at the same stack boundary. It differentiates through the selected softmax gates, router, output subspaces, and continuous recurrence tensors, but treats the discrete top-*r* expert identities and frozen basis as locally constant. This integration uses the project's existing bounded procedural TTT path; it does **not** make that path canonical or complete TTT-E2E.

## Checkpoint data

Current recurrent checkpoints store `sulora_stack_position` as a 1-based count of recurrence blocks, or `null` when SuLoRA is terminal. They also store SuLoRA dimensions, initialization seed, frozen basis, output subspaces, router, and adapter order.

Regression tests cover downstream consumption of an in-stack residual, centered finite differences for ordinary BPTT through both the preceding recurrence layer and SuLoRA tensors, bounded starter support/query gradients, current checkpoint round-trip/inference, and terminal-adapter behavior.

## Important limits

This is a bounded, tested mechanics implementation, not a paper-level reproduction, pretrained adapter, or evidence of broad language capability. It simplifies the published parameterization to one shared seeded input basis and one vector per candidate output subspace, with a small CPU-width ceiling. Hard top-*r* routing is piecewise constant during differentiation; gradients flow through selected softmax probabilities rather than changes in the discrete route identities. The project remains a bounded procedural model and this increment does not complete canonical Chimera or canonical/full TTT-E2E.
