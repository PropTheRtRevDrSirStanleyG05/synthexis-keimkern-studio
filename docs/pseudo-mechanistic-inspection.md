# Pseudo-AI mechanism inspection

## What it explains

The `natural_route` tool now returns a bounded inspection of the natural-intent router. The router rewrites supported requests into canonical inputs for existing Pseudo-AI mechanisms; it does not answer the request or execute tools. The inspection reports the actual candidate intents, each candidate's existing confidence score and rule-family reason, the router's confidence floor, the required gap between different intents, and the resulting decision. At most eight ranked candidates are included; `candidate_count` and `candidates_omitted` describe the full set without returning user payload text in candidate records.

The report distinguishes a routed request, a guard rejection, no matching mechanism, a candidate below the confidence floor, and a near-tie between intents. A routed response retains the existing canonical payload and output fields for compatibility. Ambiguous requests continue to fail upward rather than being forced into one mechanism.

## How to read it

Candidate confidence values are the router's explicit scores, not calibrated probabilities. The `reason` field names the rule family that produced each candidate. `minimum_confidence` is the acceptance floor; `required_intent_margin` is the minimum score gap over the strongest candidate for a different intent; `margin_to_alternative` is the observed gap when an alternative intent exists. A guard rejection is reported separately from score-based declines because the safety and anti-hijack checks run before candidate selection.

This makes the implemented rule matching and route gate inspectable. It is a narrow, deterministic software-mechanism explanation—not learned neural activation, Transformer-circuit, or downstream solver interpretation. It adds no persistent trace state and does not change which route is selected.

## Related geometric reasoning

The Pseudo-AI also supports exact integer-coordinate segment intersection. Its optional `explain=true` trace reports the four exact orientation determinants and the symbolic classification rule. That is a separate algorithm trace; see [Pseudo-AI reasoning suite — computational geometry](pseudo-reasoning.md#computational-geometry). Neither facility claims to expose neural circuits or learned activations.
