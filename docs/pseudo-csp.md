# Finite-domain CSP in Pseudo-AI

The Pseudo-AI tier now includes a small **constraint-satisfaction solver**. It uses classical AI search rather than a trained model: the request supplies variables, finite domains, and constraints, and the solver finds an assignment or proves that none exists.

## Example

```text
csp: WA: red|green|blue; NT: red|green|blue; SA: red|green|blue; all-different(WA,NT,SA)
```

Variables use ASCII names. Domain values are simple labels separated by `|` or commas. Supported constraints are equality (`A=B` or `A==B`), inequality (`A!=B`), and `all-different(A,B,C)`. Variable names are case-insensitive; supplied domain labels are compared exactly.

## How it solves

AC-3 arc-consistency propagation removes domain values that have no supporting value in a connected variable. When propagation cannot finish the puzzle, **minimum remaining values (MRV)** chooses the tightest variable first, with a degree tie-break, and bounded backtracking explores its remaining values. `all-different` is expanded into pairwise inequalities.

A valid assignment is returned with confidence 1.0. An unsatisfiable result is returned only after the bounded search exhaustively proves it. Malformed inputs and searches that hit a work limit abstain so the normal cascade can escalate. The solver has no learned weights, training step, corpus, or external dependencies; its query state is transient and its fixed resident estimate is reported with other Pseudo-AI mechanisms.

## Bounds

At most 20 variables, 16 values per domain, 120 binary constraints, 100,000 search nodes, and 2,000,000 constraint-support checks are allowed. Over-limit inputs decline rather than produce a partial result.
