# RWKV-7 inspiration for TTT-E2E Hidden State

RWKV-7 is an architectural inspiration for the project's separate, project-defined TTT-E2E Hidden State recurrence. The current component is not a standalone RWKV layer or a reproduction of RWKV-7, and it does not include pretrained RWKV weights or copied upstream implementation code.

## Current project component

The Hidden State component is a seed-initialized matrix-state recurrence with learned query/key/value projections, input-dependent retention and update gates, and a rank-one value-prediction-error update. It resets its state for each independent sequence. Its operational update is specific to this project; RWKV-7 informs the design at a high level but does not define the component's equations.

The project's bounded support/query meta-learning method is separate from the token-local Hidden State recurrence. Neither method is a complete implementation of the TTT-E2E paper recipe, and the project makes no claim of RWKV-7 equation or implementation parity. The app's editable Chimera stack uses TTT-E2E Hidden State as one cooperating recurrence layer, not a standalone RWKV model.

## Sources

- [RWKV-7 paper](https://arxiv.org/abs/2503.14456) describes the RWKV-7 recurrent architecture and its fast-weight state update.
- [Official RWKV-LM repository](https://github.com/BlinkDL/RWKV-LM/tree/main/RWKV-v7) provides implementation context. The project uses no copied repository code.
- [TTT-E2E paper](https://arxiv.org/html/2512.23675) and [TTT layers paper](https://arxiv.org/html/2407.04620) describe test-time-training methods distinct from the project's Hidden State recurrence.
- [TTT-E2E repository](https://github.com/test-time-training/e2e) is a source reference; no code from it is used.

These sources motivate architectural comparisons only. They do not establish that the project's bounded recurrence reproduces RWKV-7 or canonical TTT-E2E.
