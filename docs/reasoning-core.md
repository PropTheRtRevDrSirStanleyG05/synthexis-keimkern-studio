# Recurrent Reasoning Core + Escalation Tiers (2026-12-25)

## Tier order (Stanley, 2026-12-25)

1. **Tier 1** — Pseudo-AI + Chimera + calculator grounding + reasoning core. Answers first, locally.
2. **Tier 2** — No-Auth APIs + BYOK APIs, same tier. Outbound OFF by default; explicit opt-in in GUI settings / `KEIMKERN_ESCALATION=1`; only the current prompt leaves the machine unless `send_context` is separately enabled; private context/memory never sent by default; BYOK keys are the user's own, referenced by environment-variable name and never persisted or shared; no shared/master keys. Public/tunnel profile hard-rejects Tier 2.
3. **Tier 3** — local GGUF, FINAL tier, offline last resort, lazy load. GGUF weights are never modified; Chimera-side synchronization only.

Verified Tier 2/3 answers (verifier ≥ 0.8) distill back into Tier 1 generation memory / teacher records / Titans traces so repeats answer locally. Neutral answers are delivered but not learned; deterministic mismatches are rejected and fall through to the next tier.

Seed AI / seedification was removed 2026-12-25: seedify family, native-seed, seeded flagship library, conductor host, seedified-teacher pipeline, seeded-experts API, and the keimseed CLI are deleted. GGUF/Safetensors tensor parsing survives as `src/model_file.rs` (plain stored-weight file reading for the GGUF tier/Chimera bridge).

## Reasoning core

100M-class recurrent latent reasoning brain inside `CentralExecutive::finalize_answer`: Chimera formula (State Matrix → LIV → TTT-E2E → SuLoRA → ROSA → Gated DeltaNet → Titans → RMA → JEPA), d=768 concept vectors, 12 macro-blocks, no token/vocab head, no persistent-memory role (core Titans/RMA are ephemeral scratch; verified traces record back to ChimeraState).

Measured parameter breakdown (full config, arithmetic): bridge 6,881,280; Chimera mixers 36,028,416; JEPA predictors 21,233,664; SuLoRA MoE (32 experts, top-4) 39,223,296; readout heads 592,896; **total 103,959,552**. Stored packed ternary ≈ 24,950,292 bytes; Q8 = 103,959,552 bytes. No KV cache, O(1) recurrent state per branch.

Presets (effective reasoning compute, not stored knowledge; 100M params ≈ 200M bits, cold-trivia ceiling stays): Off = 1 pass, **1B = 10 passes (default, 2 branches × 5 loops)**, 4B = 40 (4×10), 9B = 90 (6×15). FiLM loop conditioning, anchor re-injection, calculator checkpoints every 2 loops, hypernetwork phase shifting (decompose/retrieve → hypothesize/analogize → verify/prune → synthesize), negative-memory branch rejection, adaptive halting within cap. Setting: GUI Settings radio group, API `reasoning_preset` / `KEIMKERN_REASONING_PRESET`, core install via `KEIMKERN_REASONING_CORE=tiny|full`.

Training: synthetic verified curriculum (calculator arithmetic, logic, state-tracking) with latent regression objectives; held-out improvement measured in tests. Honest limits: no GPU here, initial weights are deterministic-initialized stored packed weights (not frontier-trained), full-size latency must be benchmarked on target hardware; tiny-config preset latencies in tests are not full-size claims.

## Architecture additions (2026-12-25, "Add all of them, full integration")

`src/architecture_additions.rs`, production-wired into `CentralExecutive` (2026-12-26 completion; proof trace on every finalized answer). Call sites: router `choose` in `process()` and at the top of `finalize_answer()` (may only reduce local reasoning preset for task types with verified success history; Tier 2/3/Abstain never blocks or rewrites a draft — escalation ordering stays with the api.rs cascade, which also consults the router and records a Tier-1-decline failure at the Tier 2 gate and sets tier availability from actual config), router `record` on verified success/failure after finalize, skill `retrieve` before candidate scoring (hit = attribution + outcome evidence; templates are never substituted for a draft), skill `learn_from_trace` on verified answers, consolidator `push_trace` on every finalized answer and a canary-gated `cycle` inside `consolidate_memory()` (every 32 answers) plus skill pruning, latency governor over the configured preset from the previous finalize wall time. All three stores are hard-capped with counted evictions (router 64 task types, consolidator 512 traces, skills 256; string caps on traces/patterns/templates) and included in brain `resident_bytes`; counters surface in attribution, trace sources, and `GET /v1/orion-synthexis/brain`.

1. **Sleep consolidation + regression gate** — dedup, contradiction resolution (higher verified score wins), forgetting-curve decay, canary-gated commit with Lock Skill snapshot rollback. Test: poisoned update rejected/rolled back, good update commits. Resident: traces ×2 (snapshot), KB-scale in tests (218 B fixture).
2. **Calibrated uncertainty router** — per-task-type verified-outcome predictor choosing preset vs Tier 2 vs Tier 3 vs abstain, cost/latency preferences, conformal-style abstention threshold. Held-out calibration error 0.209 in test; resident 192 B fixture (<1 MB).
3. **Proof-carrying answers** — structured `AnswerTrace` (tier, mechanism, confidence, sources, calculator checks, preset/passes/halt, verified/generated spans, snapshot id, replay hash) on every finalized answer; deterministic replay check tested.
4. **Code execution verification loop** — sandboxed python3 (`-I`, cleared env, temp cwd, hard timeout+kill, output cap), repair-from-real-errors bounded iterations, verified-only labeling, honest UNVERIFIED fail-closed. Test: buggy candidate caught+repaired in 2 iterations, timeout contained. Honest bound: process isolation, not a kernel sandbox.
5. **Multi-hop retrieval** — hybrid BM25 + HDC hypervector index (no embedding model), query decomposition, trust + temporal-validity scoring, cited evidence assembly. Test recall/citations; resident 748 B fixture.
6. **Skill library / program synthesis** — verified traces compressed to slot-pattern macros, retrieved/composed on similar problems, versioned success stats, consolidation pruning. Test: skill reused on held-out similar problem.

Honorable mentions: prompt-injection isolation (provenance-tagged untrusted spans, instruction-like lines neutralized), latency/thermal governor (preset auto-degrade by measured latency/device profile), per-user SuLoRA adapters (local, exportable JSON; 24,576 B at dim 768 rank 4).
