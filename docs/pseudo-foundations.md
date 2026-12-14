# Bounded formal and graph solvers in Pseudo-AI

This module adds six training-free algorithm families through explicit payloads: context-free grammar recognition, DFA minimization, bounded Petri-net analysis, floating-point linear-system solving, maximum flow/minimum cut, and minimum spanning forests. These solvers operate on the model and values in the request; they do not train, infer missing facts, or replace a general language model. They are one deterministic subset of the broader training-free Pseudo-AI scope, which can also include stochastic inference and search.

Every request begins with one of `cfg:`, `dfa:`, `petri:`, `petri-deadlocks:`, `linear:`, `maxflow:`, or `mst:`. Within payloads, fields are separated by semicolons. An unsupported, malformed, or over-budget request declines so the combined route can continue.

## Grammar recognition and ambiguity counting

`cfg:` runs the CYK algorithm for a context-free grammar in Chomsky normal form. Tokens are whitespace-separated. Terminal productions use double quotes; binary productions name two nonterminals. Separate production clauses with `|`; use `/` between alternatives for the same left-hand side.

```text
cfg: start=S; tokens=a a a; rules=S->S S|S->"a"
```

This recognizes the three-token sequence and reports the number of parses, capped at one million. Epsilon productions, unit productions, and productions outside this CNF subset are unsupported.

## DFA minimization

`dfa:` takes a complete deterministic transition table. The solver removes states unreachable from the start state, then refines equivalence classes and returns a minimal reachable DFA.

```text
dfa: states=A,B,C,D; alphabet=0,1; start=A; accept=C; transitions=A,0,B|A,1,C|B,0,B|B,1,C|C,0,C|C,1,C|D,0,D|D,1,D
```

Each transition has the form `from,symbol,to`. There must be exactly one transition for every state/symbol pair. Use `accept=` for an empty accepting set.

## Bounded Petri nets

`petri:` searches the capacity-bounded reachability graph for a supplied target marking and returns a shortest firing sequence when reachable. `petri-deadlocks:` explores the graph completely and counts reachable deadlock markings; omit `target` for this mode.

```text
petri: places=p,q; initial=p:1; capacity=p:1,q:1; target=q:1; transitions=move:p:1>q:1|back:q:1>p:1
```

A marking is a comma-separated list such as `p:1,q:0`. Unlisted places default to zero. A transition is `name:consumed-tokens>produced-tokens`; either side may be empty. A transition that would exceed a place capacity is disabled.

## Linear systems

`linear:` solves `A x = b` by tolerance-aware reduced row-echelon elimination. Rows of `A` are separated with `|`; coefficients and the right-hand side are comma-separated.

```text
linear: a=1,1|1,-1; b=3,1
```

The result distinguishes a unique solution, infinitely many solutions (with a particular solution and null-space basis), and an inconsistent system. Values must be finite. The reported values are rounded to six decimal places; classification uses a scale-aware floating-point tolerance, so this is numerical rather than exact rational algebra.

## Maximum flow and minimum cut

`maxflow:` accepts a directed capacitated graph and reports both the maximum flow and a matching minimum-cut capacity, using Edmonds–Karp augmenting paths.

```text
maxflow: source=s; sink=t; edges=s,a,3|s,b,2|a,b,1|a,t,2|b,t,3
```

Each edge is `from,to,capacity`. Parallel capacities are added. Capacities must be finite and nonnegative.

## Minimum spanning tree or forest

`mst:` accepts an undirected weighted graph and runs Kruskal's algorithm. A connected graph returns a minimum spanning tree; a disconnected graph returns a minimum spanning forest.

```text
mst: nodes=A,B,C,D; edges=A,B,3|A,C,1|B,C,2|C,D,4|B,D,7
```

Each edge is `node-a,node-b,weight`. Weights may be negative but must be finite.

## Bounds and escalation

The whole request is limited to 8 KiB. The per-method limits are:

- CYK: 64 tokens, 256 productions, and two million chart operations; parse counts cap at one million.
- DFA: 256 states and 32 alphabet symbols; the transition table must be complete.
- Petri nets: 12 places, 64 transitions, capacities up to 64 tokens per place, and at most 40,000 explored markings.
- Linear systems: at most 32 rows and 32 unknowns.
- Maximum flow: 256 nodes and 4,096 directed edges.
- Minimum spanning forest: 1,000 nodes and 10,000 edges.

The algorithms report results only when their declared search is complete or the numerical check succeeds. Invalid and over-limit inputs decline upward rather than returning partial answers. Mechanism attribution uses `cfg-cyk`, `dfa-minimization`, `petri-reachability`, `petri-deadlocks`, `linear-algebra-rref`, `max-flow-min-cut`, and `minimum-spanning-forest`.