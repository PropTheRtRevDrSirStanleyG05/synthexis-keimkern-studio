# Pseudo-AI reasoning suite

The reasoning suite adds bounded algorithms that solve a supplied problem before Orion-Synthexis escalates to generation. It performs no model training and does not fill in unknown inputs. Results are exact, or numerically converged where noted, **relative to the probabilities, rewards, costs, scores, and geometry supplied by the caller**. Unsupported or ambiguous inputs decline upward.

All mechanisms are available through the standard Pseudo-AI chat cascade and the `pseudo_more` API/tool operation. Each uses an explicit prefix. Examples below are also valid direct queries.

## Sequence and decision inference

**Hidden Markov model (Viterbi).** Supply all hidden states, initial probabilities, transition rows, emission rows, and observations. Every probability must be in `[0,1]`; the initial distribution and each transition/emission row must sum to 1 within tolerance.

```text
hmm: states=Rainy,Sunny; start=Rainy:0.6,Sunny:0.4; trans=Rainy>Rainy:0.7,Rainy>Sunny:0.3,Sunny>Rainy:0.4,Sunny>Sunny:0.6; emit=Rainy>walk:0.1,Rainy>shop:0.4,Rainy>clean:0.5,Sunny>walk:0.6,Sunny>shop:0.3,Sunny>clean:0.1; obs=walk,shop,clean
```

Returns the most likely hidden-state sequence and its log probability. Limits: 32 states and 512 observations.

**Finite Markov decision process.** Supply the discount factor, finite state set, state rewards, and state/action/next-state/probability transitions. Each state/action transition row must sum to 1. Value iteration returns the optimal action and value for every state when it converges.

```text
mdp: gamma=0.9; states=A,B; rewards=A:0,B:1; transitions=A>go>B:1|A>wait>A:1|B>stay>B:1
```

The discount must be in `[0,1)`, with at most 64 states and 10,000 value-iteration steps.

## Exact optimization

**0/1 knapsack** maximizes total value subject to an integer capacity. Each item is `name:weight:value`.

```text
knapsack: capacity=7; items=maple:4:9|oak:3:7|pine:2:4
```

Limits: 200 items, capacity 20,000, and at most 4 million dynamic-programming cells.

**Minimum-cost assignment** finds a one-to-one assignment for a square cost matrix; rows and columns are numbered from zero.

```text
assign: 5,2,4; 3,6,1; 4,2,7
```

Subset dynamic programming is limited to 12 rows/columns.

**Two-variable linear program** solves `direction * (c1*x + c2*y)` with `x,y >= 0` and inequalities `A*x + B*y <= C`. The supported bounded form requires nonnegative `A,B` and at least one constraint that bounds each variable.

```text
lp: direction=max; objective=3,2; constraints=1,1,4|1,0,2|0,1,3
```

The solver enumerates feasible vertices and declines if no bounded feasible solution is established. It accepts at most 100 constraints.

**Boolean sum-of-products minimization** uses Quine–McCluskey plus bounded exact cover search. Variables are listed in order; the first variable is the most-significant minterm bit. Optional `dontcare` minterms can be included.

```text
bool: vars=ABCD; minterms=0,1,2,5,6,7; dontcare=8
```

At most six variables (64 minterms) and 250,000 exact-cover search nodes are supported.

## Graph and sequence algorithms

**Weighted shortest path** uses directed nonnegative edge costs and Dijkstra's algorithm.

```text
route: source=A; target=D; edges=A>B:4|A>C:1|C>B:1|B>D:2|C>D:8
```

Limits: 500 vertices and 2,000 edges. A valid but unreachable target is reported as unreachable.

**Global sequence alignment** uses Needleman–Wunsch with integer match, mismatch, and gap scores.

```text
align: match=2; mismatch=-1; gap=-2; a=GATTACA; b=GCATGCU
```

Each sequence is limited to 500 characters and 250,000 DP cells.

**Critical-path scheduling** computes earliest completion times and a longest dependency path for a directed acyclic graph. Durations must be explicit and nonnegative.

```text
critical: durations=A:3,B:2,C:4,D:1; deps=A>B,A>C,B>D,C>D
```

A dependency cycle, unknown task, or more than 500 tasks declines.

## Computational geometry

**Convex hull** uses the monotone-chain algorithm; input is a whitespace-separated list of `x,y` points.

```text
hull: 0,0 1,0 1,1 0,1 0.5,0.5
```

Returns the hull vertices and enclosed area; up to 1,000 points are accepted.

**Point-in-polygon** classifies a point as inside, outside, or on the boundary of a polygon whose vertices are given in order.

```text
inside: polygon=0,0|4,0|4,4|0,4; point=2,2
```

The polygon can contain up to 1,000 vertices and must have at least three.

## Knowledge inference

**Positive function-free Datalog** answers a supplied query by bounded backward chaining over explicit ground facts and positive Horn rules. It supports neither negation, arithmetic, nor function symbols. Queries return only fully proved results: an unproved query declines upward instead of asserting that it is false.

```text
datalog: facts=parent(alice,bob)|parent(bob,carol)|parent(carol,dana); rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y); query=ancestor(alice,Y)
```

This returns the proven bindings for `Y`. Limits: 512 facts, 128 rules, at most 32 body atoms per rule, 8 arguments per atom, and 1,024 combined facts/rule atoms. Proof search is capped at depth 32, 20,000 steps, and 50 results; hitting a bound declines upward. Requests share the 8 KiB input cap.

Add `explain=true` to inspect premise dependence:

```text
datalog: facts=parent(alice,bob)|parent(bob,carol); rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y); query=ancestor(alice,Y); explain=true
```

For each returned binding, the answer includes a smallest supplied-fact support found within the bounded proof results, then removes each base fact once and reruns the query. `counterfactual-flips` lists facts whose individual removal makes that binding unprovable; alternate proofs can make a premise non-essential. This is symbolic proof provenance under the supplied facts and rules, not evidence that the supplied premises are true or that they cause a real-world event. Explanation mode is capped at 32 base facts, and it declines if any rerun reaches the ordinary depth, step, or result limit.

Add `trace=true` to show one selected successful backward-proof path per answer:

```text
datalog: facts=parent(alice,bob)|parent(bob,carol); rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y); query=ancestor(alice,Y); trace=true
```

The trace lists numbered rule applications as derived atoms, matched base facts, and the supplied-fact support for each answer. Failed branches are omitted, so this is not a full search log, neural activation trace, or causal analysis. Trace details are capped across the whole response at 128 events and 4,096 event-text bytes; if another event would exceed either cap, the answer ends with `trace-truncated=true (caps: 128 events / 4096 bytes)`. The proof results themselves remain unchanged.

## Boundaries and interpretation

Inputs are intentionally machine-readable rather than open-ended natural language. Identifiers are short alphanumeric names with `_` and `-`; each request is capped at 8 KiB. The solvers do not execute tools, retrieve external data, infer missing model parameters, or certify that a supplied model is true. In particular, HMM and MDP outputs depend on the caller-provided model; optimization outputs depend on the stated objective and constraints.
