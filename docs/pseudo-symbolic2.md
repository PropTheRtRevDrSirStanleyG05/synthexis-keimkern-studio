# Pseudo-AI symbolic round 2

From Stanley's second Google share (2026-12-12), missing mechanisms only:
symbolic/HDC-JEPA masked-token predictor (latent = PPM distribution in HDC
space, energy = 1-cosine), non-neural TTT (online CTW/PPM counts + HDC
accumulator, symbolic-loss surprise gating — writes only when loss exceeds
threshold), MegaHAL bidirectional Markov generation, compact lexical
ontology (hypernym chains/synonym/antonym/causal, builtin), reservoir/
echo-state spike (fixed reservoir, ridge readout; sine MAE bench).
Explicit shapes: `ontology:`, `is a X a Y`, `megahal:`, `jepa predict:`,
`ttt predict:`, `ttt learn:`, `reservoir:`. Resident ~8 KB accounted.
