# MoSLoRA primary-source notes

## Method identified

The primary-source method matching “Subspace-LoRA” here is **Mixture-of-Subspaces LoRA (MoSLoRA)**, proposed by Taiqiang Wu, Jiahao Wang, Zhe Zhao, and Ngai Wong. It is not a bank of separately seeded low-rank branches. The paper factorizes a LoRA update into rank-1 components and inserts a trainable, input-agnostic square mixer between the two factors:

```text
h + scale · B(W(Ah))
```

Equivalently, for row-vector notation, `h + (alpha / rank) · h A W B`, with `A ∈ R[input, rank]`, `W ∈ R[rank, rank]`, and `B ∈ R[rank, output]`. A full `W` can mix every `A_i B_j` rank-1 subspace; the ordinary LoRA identity mixer is a special case. `W` is shared across inputs rather than an input-dependent expert router. The paper's displayed equations omit a scalar; the authors' PEFT implementation uses the standard LoRA scale `lora_alpha / rank`.

The paper reports the standard LoRA initialization for `A` and `B` (Kaiming-uniform `A`, zero `B`) and compares mixer initializations. Zero-initialized `W` prevents convergence; the paper favors Kaiming-uniform and orthogonal choices. The official author implementation initializes both `A` and `W` with PyTorch Kaiming-uniform when mixer mode is enabled, initializes `B` to zero, and computes `B(W(A(dropout(h)))) * (lora_alpha / rank)`. One official commonsense training script uses rank 16 and alpha 32 (scale 2). This implementation keeps rank and alpha explicit and uses the same `alpha/rank` scaling with bounded project-specific defaults; it does not claim to reproduce the paper's benchmark hyperparameters.

The clean-room initializer uses deterministic Kaiming-uniform with PyTorch Linear's default `a=sqrt(5)` bound `1/sqrt(fan_in)` for A and W. B begins at zero. All three matrices A, W, and B are continuous trainable parameters.

## Difference from the existing project adapter

`SeededLowRankAdapter` computes and averages `K` independent branch updates `B_s(A_s h)/(rank·K)`. It has no trainable rank-by-rank mixer. It is therefore **not MoSLoRA-equivalent**. It must remain a separately named/serializable adapter for existing checkpoints and users who choose that design.

## Project integration boundary

KeimKern Studio has no pretrained Transformer linear layer to augment or merge into. Its MoSLoRA component is a clean-room `A-W-B` low-rank residual added after the cooperating recurrence stack and before the existing procedural readout. It uses the same source-defined trainable mixer mechanism, but this bounded procedural insertion is not a reproduction of the paper's full PEFT experiments, host model, rank/alpha recipes, or merged-weight inference path. All continuous adapter tensors `A`, `W`, and `B` must be in both the ordinary trainer and the full-parameter TTT flat-vector/autodiff path.

## Sources

- Wu et al., [Mixture-of-Subspaces in Low-Rank Adaptation, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.450/), pages 7880–7899, DOI [10.18653/v1/2024.emnlp-main.450](https://doi.org/10.18653/v1/2024.emnlp-main.450).
- Full paper text and v4: [arXiv:2406.11909](https://arxiv.org/abs/2406.11909).
- Authors' [official implementation repository](https://github.com/wutaiqiang/MoSLoRA); the source inspected was [`visual_instruction_tuning/peft/tuners/lora/layer.py`](https://raw.githubusercontent.com/wutaiqiang/MoSLoRA/main/visual_instruction_tuning/peft/tuners/lora/layer.py). The repository is presented as research reproduction code modified from PEFT/XTuner/Diffusers; this project uses the method description only and does not copy upstream implementation code.
- Authors' [commonsense MoSLoRA training script](https://raw.githubusercontent.com/wutaiqiang/MoSLoRA/main/commonsense_reasoning/train_moslora.sh) specifies `rank=16`, `alpha=32`.
