# Bayesian-network inference in Pseudo-AI

Pseudo-AI now includes a small, training-free Bayesian-network specialist. Supply the categorical variables, prior and conditional probabilities, observed evidence, and one variable to query; the solver enumerates the finite joint distribution and returns the resulting posterior.

```text
bayes:
node Rain: no|yes
prior Rain: no=0.8,yes=0.2
node Sprinkler: off|on
prior Sprinkler: off=0.9,on=0.1
node Wet: no|yes
parents Wet: Rain,Sprinkler
cpt Wet | Rain=no,Sprinkler=off: no=0.99,yes=0.01
cpt Wet | Rain=no,Sprinkler=on: no=0.2,yes=0.8
cpt Wet | Rain=yes,Sprinkler=off: no=0.1,yes=0.9
cpt Wet | Rain=yes,Sprinkler=on: no=0.01,yes=0.99
evidence: Wet=yes
query: Rain
```

This produces the posterior distribution for `Rain` given `Wet=yes`. Variable names are case-insensitive; state labels are exact identifiers. Use one directive per line. A root variable needs a `prior`; a variable with parents needs a `parents` declaration and one `cpt` row for every parent-state combination. Every probability in a row must be between 0 and 1, and each row must sum to 1 within a small numeric tolerance.

This is exact inference **under the network you supplied**, not a source of new empirical probabilities. It performs no training, calibration, external lookup, or data ingestion. The posterior can be mathematically exact while the model assumptions or input probabilities are wrong.

The exact implementation accepts up to 8 variables, 8 states per variable, 100,000 full assignments, 256 input statements, and 16 KiB per query. It rejects malformed, cyclic, incomplete, and over-budget networks rather than returning partial results. Evidence with zero probability is reported as impossible under the supplied network.

## Approximate sampling for larger state spaces

`bayes-sample:` uses likelihood weighting instead of enumerating every joint assignment. It samples unobserved nodes in topological order, fixes observed evidence, and weights each draw by the likelihood of that evidence under the sampled parent states. The weighted query-state frequencies approximate the posterior.

```text
bayes-sample: samples=20000; seed=42
node Rain: no|yes
prior Rain: no=0.8,yes=0.2
node Wet: no|yes
parents Wet: Rain
cpt Wet | Rain=no: no=0.99,yes=0.01
cpt Wet | Rain=yes: no=0.1,yes=0.9
evidence: Wet=yes
query: Rain
```

`samples` defaults to 10,000 and must be between 100 and 100,000. `seed` is optional; setting it makes the run reproducible. The result reports effective sample size as a diagnostic and explicitly marks the posterior as approximate. Rare evidence can make most weights tiny or zero, so low effective sample size signals an unstable estimate; no accepted likelihood is not proof that the evidence is impossible. Sampling accepts up to 8 variables, 8 states each, 256 statements, and 16 KiB of input, including joint spaces up to 16,777,216 assignments.

Exact inference remains the better choice for small networks when a precise answer is desired. Sampling is a separate stochastic, training-free method for larger finite networks; neither method validates the supplied probabilities against real-world evidence.

Both mechanisms are available through the normal Orion-Synthexis Pseudo-AI cascade and the `pseudo_more` tool, with attribution `exact-bayesian-network` or `likelihood-weighting-bayesian-sampling`. These additions are not part of the earlier round-two benchmark measurements.
