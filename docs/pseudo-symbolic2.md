# Pseudo-AI symbolic round 2

From Stanley's second Google share (2026-12-12), missing mechanisms only:
symbolic/HDC-JEPA masked-token predictor (latent = PPM distribution in HDC
space, energy = 1-cosine), non-neural TTT (online CTW/PPM counts + HDC
accumulator, symbolic-loss surprise gating — writes only when loss exceeds
threshold), MegaHAL bidirectional Markov generation, compact lexical
ontology (hypernym chains/synonym/antonym/causal, builtin), reservoir/
echo-state spike (fixed sparse deterministic reservoir with online RLS
readout; sine MAE bench). The reservoir intentionally uses no PRNG-generated
weights to respect Tier 1 isolation; this differs from the requested random
ESN wording and remains a synthetic demo, not language-quality evidence.
RLS uses forgetting factor 0.99 and diagonal ridge initialization; width is
capped at 128. Its `observe_verified` API widens after four consecutive
above-threshold verified records into a disjoint new coordinate block. The API
feeds it only from verifier-approved generated responses after successful
delivery. Each accepted live generation is paired with a deterministic local
solver anchor. Private APIs can also read bounded teacher JSONL records from
the session directory or `KEIMKERN_TEACHER_RECORDS`; only
deterministic-verifier accepted rows are learned, paired 1:1 with verified
local solver anchors, and deduplicated across restarts. That path currently
trains the byte RLS and local Forward-Forward prototypes only. Aligned top-k
pieces (capped at 64 positions × 4 candidates per row) feed probability-scaled
feature updates, not a token-distribution or KL objective; predictive-
coding/Titans distillation and semantic generalization remain unimplemented.
The private local API atomically persists/restores the checksummed RLS
reservoir state and a separate
checksummed auxiliary snapshot containing bounded symbolic TTT counts and CfC
horizon state (1 MiB file cap); public API instances do not persist either
snapshot. TTT is capped at 256 contexts, 16 next-token alternatives per
context, 32 characters per token, and 512 input tokens per explicit update.
Verifier-approved text pairs also update a two-layer, 16-unit local
Forward-Forward prototype using fixed analytical non-PRNG initialization,
goodness-margin positive updates, and a deterministic reversed-answer negative
sample; weights persist with the auxiliary state. This is not a trained PCN or
quality-validated language learner. The fixed-coefficient CfC cell tracks
three closed-form time horizons and modulates the local TTT surprise threshold;
its weights are not trained, and dynamics are not quality-validated. API Pseudo-AI/cache/rule hits, generic `Cascade::ask` responses, the desktop
direct Pseudo-AI fallback, and pseudo tool results pass through a shared
`Symbolic2Engine::condition_response` path (including the offline `RealPredictor`
evaluation harness): each bounded query/response/mechanism triple enters a fresh CfC input state followed by a fixed contractive 16-unit dense DEQ solve. A fixed HDC specialist mix gates CfC byte-feature inputs and DEQ input lanes with bounded gains (0.875–1.25, neutral for uniform weights); the active mechanism label contributes a bounded one-quarter shift toward its specialist family. Each DEQ iteration calls the local symbolic TTT predictor on at most two trailing response tokens and dispatches explicit `ontology:` / `is a` query shapes through the ontology solver. On iteration zero only, explicit CSP, `equal:`, `strips:`, `modelcheck:`, `bayes:`, `abstract:`, `simplify:` e-graph IR, `cegis:` synthesis, `atn:` parsing, `cfg:`, `dfa:`, `petri:`, `linear:`, `maxflow:`, and `mst:` payloads up to 256 bytes are also dispatched to their bounded solvers. Their bounded hints and small current-latent feedback enter one reserved lane. A read-only Forward-Forward goodness contrast (response versus reversed-byte corruption) enters the other lane only after verifier-gated positive/negative updates. This is not broader CSP/IR solver interleaving. The solver uses 4–32 steps; API, desktop Pseudo-AI fallback, and evaluation predictor honor `KEIMKERN_PSEUDO_DEQ_STEPS`, while generic `Cascade` exposes `set_pseudo_deq_iterations`; private API snapshots preserve the setting. The fixed point selects a surface lead-in only for long prose that lacks an existing direct-answer/discourse opening; short, numeric, JSON, detected code-like output, and Markdown list/table shapes are protected by heuristics.
This does not guarantee naturalness; style quality is unmeasured. Explicit shapes: `ontology:`, `is a X a Y`,
`megahal:`, `jepa predict:`, `ttt predict:`, `ttt learn:`, `reservoir:`. The
RLS reservoir alone accounts for under 8 KiB at width 32; this is not a
measurement of whole-engine memory or latency.
