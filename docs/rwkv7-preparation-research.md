# RWKV-7 source notes for TTT-E2E Hidden State

RWKV-7 is a high-level architectural inspiration for the project's separate, project-defined TTT-E2E Hidden State recurrence. The current component has its own bounded, seed-initialized matrix-state update; it is not a standalone RWKV-7 layer, a reproduction of the RWKV-7 equations, or a use of RWKV-7 weights or implementation code.

## Primary sources

- [RWKV-7 paper, v2](https://arxiv.org/html/2503.14456v2) describes the RWKV-7 recurrent state update and preparation path.
- [Official RWKV-LM x070 training implementation](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/train_temp/src/model.py) provides implementation context.
- [Official RWKV-LM simplified x070 training source](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/train_temp/rwkv7_train_simplified.py) provides a simplified training example; the paper is the research reference.
- [Official RWKV-7 NumPy implementation](https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_v7_numpy.py) is an additional source reference.
- [TTT-E2E paper](https://arxiv.org/html/2512.23675) and [TTT layers paper](https://arxiv.org/html/2407.04620) describe test-time-training methods that are distinct from RWKV-7 and from the project's token-local Hidden State recurrence.

## Project boundary

In KeimKern Studio, the TTT-E2E Hidden State component uses learned query/key/value projections, input-dependent retention and update gates, and a rank-one value-prediction-error state update. The recurrence is project-defined and sequence-local. RWKV-7 is inspiration only; the current application has no selectable standalone RWKV layer. The project's bounded support/query meta-learning path is a separate method and does not make the Hidden State layer canonical TTT-E2E.
