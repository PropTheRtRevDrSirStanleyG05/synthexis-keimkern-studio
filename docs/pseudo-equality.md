# Ground equality reasoning with congruence closure

Pseudo-AI now includes a bounded, deterministic equality engine for explicit ground terms. It computes the consequences of supplied equalities under the rule of function congruence: if `a=b`, then `f(a)=f(b)`; nested applications are handled recursively.

```text
equal: equations=a=b|b=c; disequalities=f(a)!=f(d); query=f(a)=f(c)
```

The `equations` directive is required and can be `-`; `disequalities` is optional. Terms are identifiers or function applications such as `f(a,g(b,c))`. Multiple relations are separated by `|`; the query is one equality.

The result distinguishes three outcomes:

- **Equality entailed:** the two query terms are in the same congruence class.
- **Equality not entailed:** the supplied equations do not prove equality. This does **not** establish inequality.
- **Inconsistent:** an explicit disequality collapses after applying the supplied equalities and congruence closure.

This is ground equality reasoning over uninterpreted function symbols—not full SMT, arithmetic, quantifier reasoning, or a source of new domain facts. The inputs are the entire model being checked; the solver does not assume omitted equalities or inequalities.

Limits: 8 KiB per request, 256 equations, 256 disequalities, 512 unique ground subterms, maximum arity 16, and nesting depth 32. Malformed, unsupported, or over-budget inputs decline upward.

The `equal:` prefix is available through the normal Pseudo-AI cascade and `pseudo_more` API/tool. Attribution is `congruence-closure-equality`.
