# JEPA/TTT-class paradigms: pitch, implementation, keep/lose

Stanley (2026-12-12): "any more things like JEPA and TTT we should add?"
then "add them ALL, anywhere/everywhere possible". All 19 surfaces below
were implemented as standalone spikes (no crate deps, own RNG) and ablated
deterministically at matched bytes (compute multipliers stated where they
differ). Synthetic mechanism evidence — sign and shape, not KeimKern-scale
effect sizes. The shared Chimera recurrence and BPE token path remain the common
model integration surface. Modules are not yet wired into
lib.rs/conductor (parallel rounds own those files); integration order at
the end.

Files: `src/paradigms_memory.rs`, `src/paradigms_dynamics.rs`,
`src/paradigms_planning.rs`, `src/paradigms_training.rs` (+ matching
`examples/` runners, tests 7/9/7/11 = 34/34) and per-group docs
`docs/paradigms-{memory,dynamics,planning,training}.md`.

## Scoreboard

| Paradigm | KeimKern surface | Result (matched bytes) | Verdict |
|---|---|---|---|
| Titans surprise-gated memory | agent long-term memory, conductor | unseen-key MSE 0.0754 vs KV buffer 0.3419 (4.5x); gate saves 25% writes; exact recall loses 0.0062 vs 0.0000 | **keep** (generalizing memory; absolute surprise floor required) |
| Modern Hopfield | associative recall in state | 78.4% vs NN-over-same-patterns 81.6% vs classical 0.0% @30% flips | neutral-lose; only where gradients flow through retrieval |
| HDC/VSA | agent state binding, role/filler, cheap symbolic state | 32 pairs: 100.0% vs float VSA 22.9% @512 B/vector | **keep, clearest win** |
| Reservoir (echo-state) | cheap temporal features | NARMA-10 NRMSE 0.3697 vs random-features 0.3549; materialized 22x bytes | lose narrowly; not now |
| Hebbian/STDP | online/local adaptation, personalization | Oja 97.4% vs PCA 97.3%; STDP 81.5% = supervised counts | neutral; keep for label-free online surfaces only |
| Predictive coding | sparse selection, denoising, adapter refinement | z-MSE 0.0437 vs amortized 0.0938; OOD 0.0967 vs 0.4775; stale precision loses | **keep** (not per-token; estimate precision online) |
| Active inference / EFE | conductor + tool routing exploration | cum. reward 68.30 vs greedy 56.81 / UCB 61.17; wrong beta loses badly | **keep**, beta by horizon |
| Koopman dynamics | JEPA latent predictor on smooth surfaces | Duffing rollout 0.000231 vs MLP 0.00282; switching map loses 10x | keep conditionally (smooth latents only) |
| Neural ODE / SSM dt-awareness | tool/agent loops, irregular time | irregular-dt RK4 0.00554 vs dt-blind 0.06986; fixed-dt neutral | **keep dt-awareness** (Euler-dt compute-matched) |
| Energy-based models | candidate reranking, new backends | in-pool 0.688 vs softmax 0.594; novel-pool 0.416 vs 0.104; abstention AUROC loses | **keep** for reranking; energies uncalibrated for abstention |
| Diffusion LM head | patch infill/editing, constrained generation | diff8 85.5% vs AR greedy 58.6%, beam8 89.0% matched compute; checksum 60.0% vs beam 15.3% | keep narrow (infill/constraints; loses causal chains to beam) |
| Latent MCTS | tool-sequence planning over JEPA energy | trap world 15/18 vs greedy 2/18; open world 95x overhead for nothing; replanning survives model noise | **keep** with replanning + rollout exploration |
| Verifier test-time compute | patch harness best-of-k | hybrid best-of-8 91.8% vs single ~35%, majority 82.7% (compute x9.6); weak verifier wastes samples | **keep, strongest**; spend on test quality before k>8 |
| Self-distillation / consistency | data harvest from own outputs | consistency 66.1% vs plain 65.4% vs base 64.4% | keep small (+0.6pt); soft self-distill neutral |
| Bayesian uncertainty routing | conductor backend selection | posterior 0.812 vs point 0.765 vs oracle 0.863 (unequal evidence); misspecified prior loses | **keep** |
| Evolution strategies | non-differentiable routing/halting blocks | ES 0.1043 vs FD-GD 0.2269; CE-surrogate GD 0.0673 beats ES | keep only where no surrogate exists |
| Curriculum ordering | training schedule | final MSE identical to shuffled; anti-curriculum marginally best | **lose**; no ordering machinery |
| Synthetic data | procedural task generation | true-rule synth -42% MSE; shifted-rule +74% worse | **keep** gated on generator fidelity |
| Mixture-of-depths | per-token Chimera loop depth | heterogeneous -38% at matched compute w/ noisy router; homogeneous catastrophic lose | keep only behind measured difficulty signal + fixed fallback |
| Sparse activation | MLP/activation compute | same bytes, 1/4 MACs, equal-or-better MSE (0.1250 vs 0.1282) | **keep** (MAC saving accounting-only until sublinear top-k) |

## Honest lose list

Curriculum ordering (no effect), echo-state reservoir (random features
win, materialized bytes 22x), modern Hopfield for hard recall (argmax
wins), ES wherever a differentiable surrogate exists, diffusion head on
causal chains vs beam, EBM abstention as contrastively trained,
Koopman on non-smooth dynamics, MoD without a real difficulty signal,
synthetic data from a shifted generator, Titans for verbatim recall,
active inference at wrong beta, predictive coding with stale precision.
Each lose is scoped in its group doc — most are "wrong surface/parameter"
rather than "dead idea", curriculum and ESN being the closest to dead.

## Why these fit KeimKern specifically

The common thread with JEPA/TTT: all of these trade compute or structure
for memory. HDC binds symbolic state in bits; Titans generalizes instead
of storing; sparse activation and MoD spend FLOPs only where needed;
verifier/MCTS/Bayesian routing spend test-time compute to make a small
active model (1-2B of 122B+) behave like a bigger one; predictive
coding and EBM rerank/refine without resident weights; dt-aware SSM
matches agent/tool loops where time is irregular. None replaces Chimera
recurrence, configured generation backends, or next-token CE — they are conductor,
memory, routing, planning, and training surfaces around that core.

## Integration order

1. Verifier best-of-8 hybrid in patch harness (strongest, harness exists).
2. Bayesian + EFE conductor routing (unequal-evidence backends, exploration).
3. HDC agent-state binding (bytes win, trivial compute).
4. Titans memory for agents (generalizing long-term, surprise floor).
5. Latent MCTS over tool sequences (JEPA energy value, replanning).
6. Sparse activation + MoD behind JEPA-energy difficulty signal.
7. Predictive-coding refinement, EBM reranking, dt-aware state updates.
8. Consistency data harvest; synthetic-data fidelity gate.
9. Diffusion infill head last (needs masked-denoising training objective).
Deferred/not now: curriculum machinery, ESN reservoir, Hopfield hard
recall, ES where surrogates exist.
