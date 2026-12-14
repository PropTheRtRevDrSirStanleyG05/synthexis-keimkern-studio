# More training-free reasoning: static analysis, planning, and model checking

These specialists use explicit inputs and deterministic algorithms; none requires a training corpus or learned parameters. They return only claims supported by the supplied ranges, actions, or transition system. Malformed or over-budget requests decline to the next tier.

## Integer interval analysis

The `abstract:` specialist evaluates a small integer expression over caller-supplied variable ranges. It supports integer constants, identifiers, parentheses, unary `+`/`-`, and binary `+`, `-`, `*`, `/` with normal precedence. Division truncates toward zero.

```text
abstract: x=-4..7; divisor=0..2; expr=(x+1)/divisor
```

The result is an interval that over-approximates the values the expression can take. It flags possible or definite division by zero and possible `i64` overflow. If a range becomes unknown because of overflow or a definite divide-by-zero, it reports `unknown` rather than treating the expression as safe. Interval abstraction can produce conservative false positives because it forgets correlations between variables; “none detected” means only that this small expression analysis found no warning under the supplied ranges.

Limits: 8 KiB per request, 32 variables, 1,024 expression characters, 512 expression nodes, and 128 levels of nested unary/parenthesized syntax. Values and input bounds are signed 64-bit integers.

## Grounded STRIPS-style planning

The `strips:` specialist finds a shortest action sequence in a finite, explicitly described world. Facts are positive ground identifiers; every action supplies its preconditions, add effects, and delete effects. The search is breadth-first, so equal-length plans are resolved in the input action order.

```text
strips: init=at_a,clear_b; goal=at_b; actions=move_ab/at_a,clear_b/at_b/at_a,clear_b|move_ba/at_b,clear_a/at_a/at_b,clear_a
```

Each action is `name/preconditions/add-effects/delete-effects`; use `-` for an empty list. Actions are fully grounded: no variables, negative preconditions, conditional effects, or costs. An exhaustive search can prove there is no plan in the supplied model. If a depth, state, or expansion limit is reached before the search is complete, the solver abstains instead of claiming failure.

Limits: 8 KiB per request, 64 unique facts, 64 actions, plan depth 64, 25,000 visited states, and 200,000 action expansions.

## Finite-state temporal checking

The `modelcheck:` specialist checks two CTL state-label properties over a caller-supplied finite transition system:

- `AG(label)`: every reachable state has the label (a safety property).
- `EF(label)`: some reachable state has the label (a reachability property).

It returns an explicit witness path for a true `EF` query or a counterexample path for a false `AG` query.

```text
modelcheck: states=idle,running,fault; initial=idle; edges=idle>running|running>running|running>fault|fault>fault; labels=idle:safe|running:safe|fault:error; query=AG(safe)
```

List edges with `from>to`, separated by `|`; use `-` for no edges or no labels. A label mapping is `state:label1,label2`. Dead-end states are terminal. Only the reachable subgraph from the supplied initial state set is checked; this is a model-relative result, not a claim about an implementation whose states or transitions were omitted.

Limits: 8 KiB per request, 128 states, and 2,048 directed edges. Unsupported temporal operators, unknown states, and duplicate declarations decline.

## Access and attribution

The three explicit prefixes work in the standard Pseudo-AI cascade and the `pseudo_more` API/tool operation. Their mechanisms are attributed respectively as `integer-interval-abstract-interpretation`, `strips-state-space-planning`, and `explicit-state-temporal-checking`. The algorithms do not fetch data, execute actions, or prove that the user-supplied model accurately represents the world.
