# Training-free generative methods

Pseudo-AI now includes two bounded generators that need no neural weights or model training: weighted probabilistic context-free grammars (PCFGs) and finite-state transducers (FSTs). They create text only from rules supplied in the prompt; they do not add facts, run generated code, or make open-ended knowledge claims. These generators do not use Seed AI or Seed AI weights.

## Probabilistic grammar generation

A PCFG expands weighted alternatives in a user-provided grammar. Each alternative has an optional positive integer weight; omitted weights default to `1`. Nonterminals use angle brackets, and terminal text uses double quotes.

```text
pcfg rng_seed=7 depth=8 start=S:
<S> -> 3: "Hello " <name> "!" | 1: "Good day, " <name> "."
<name> -> 1: "Stanley" | 1: "friend"
```

The result is one grammar-valid sentence, such as `Hello friend!`. Supplying `rng_seed=7` fixes the random-number-generator (RNG) seed for repeatable pseudorandom sampling. The same value can be written as `--rng-seed=7` or `--rng-seed 7`. If `rng_seed` is omitted, a deterministic RNG seed is derived from the prompt. `depth` defaults to `8` and can be set from `0` to `16`; if a sampled branch exceeds the depth or output budget, the generator backtracks and tries another alternative.

## Finite-state generation

An FST emits text on each transition and stops at an accepting state. Transition weights default to `1`.

```text
fst rng_seed=7 steps=4 start=ready accept=done:
ready -> greeting 3: "Hello "
ready -> greeting 1: "Good day, "
greeting -> done 1: "Stanley!"
```

The generator samples a bounded path to an accepting state. `steps` defaults to `8` and can be set from `1` to `32`; dead ends are backtracked, and a request declines if no acceptable nonempty path is found within the search budget.

Both forms accept an optional leading `generate` word, such as `generate pcfg rng_seed=7: ...`. Inputs are limited to 8 KiB, generated output to 2 KiB, and each generation request has fixed rule, transition, and search-work caps. “Fixed RNG seed” means repeatable pseudorandom sampling; it is unrelated to Seed AI. PCFG/FST generation does not use Seed AI, Seed AI weights, or Seed AI APIs. The reported confidence is about satisfying the supplied grammar or state path—not whether the text is true. Nothing in these commands executes code or changes persistent learning state.
