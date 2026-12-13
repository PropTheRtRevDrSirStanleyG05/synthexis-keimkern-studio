# Unified session state — Chimera transferable pseudo ↔ real

Stanley (2026-12-12): "the Chimera Layers might even be transferable
between the Pseudo-AI and Real-AI which would be useful since I
intend them to use the same API under the same API ID."

Implemented: one `UnifiedSession` (`src/session_state.rs`) per
(model id, session id) under the same API model id
(`orion-synthexis`). Pseudo tiers and generated tier read/write the
same state; neither side starts cold.

## What is shared

- **Chimera recurrence** — serialized `KeimState` (KEIMST1: matrix
  fast-state per effective layer, LIV conv history, ROSA masks,
  conditioning, alpha gates; cfg fingerprint validated, fail-closed
  on mismatch/corruption). Pseudo turns absorb into it
  (`KeimModel::absorb_text` steps the transcript delta through the
  recurrence without generating); generation restores it and steps
  only the unabsorbed prompt delta, so OpenAI clients resending the
  full transcript never double-step tokens. On a fresh recurrence
  the generator instead gets a compact context digest (name, topic,
  slots, facts) prepended — context is never double-counted.
- **Dialogue state** — slots, pending slot-filling form, topic
  stack, user name, sentiment EMA, history, synced both ways with
  the conversational engine (`snapshot_engine`/`apply_snapshot`).
- **Memory** — facts (`session_fact`) plus verified Q&A. Pseudo
  exact answers enter verified memory; generated answers enter only
  at verifier score ≥ 0.8 (same bar as self-improvement), then the
  retrieval/dialogue tier can answer from them without waking the
  generator. Failed-verifier generations are counted, not learned.
- **TTT/JEPA state** — opaque bounded blobs + counters
  (`ttt_blob`/`jepa_blob`, `ttt_updates`, `jepa_energy_ema`) carried
  with the session lifetime; bridge/predictor owners serialize
  their own state into the carrier.
- **Counters/attribution** — pseudo/generated turns, verifier
  pass/fail, last tier/mechanism, Chimera bytes and tokens absorbed,
  exposed in every chat response (`orion_synthexis.session`) and via
  the session endpoints.

## API surface

- Chat: same `model: "orion-synthexis"` + `session_id` (or OpenAI
  `user`) across pseudo and generated turns. Opt out per request
  with `"session_state": false` (fresh recurrence, no recording).
- `POST /v1/orion-synthexis/session` `{session_id, model_id?}` —
  inspect (Chimera bytes/tokens, slots, topic, facts, verified Q&A
  count, counters, resident bytes).
- `POST /v1/orion-synthexis/session/fact` `{key, value, ...}` —
  remember a fact visible to pseudo tiers and the generator digest.
- `POST /v1/orion-synthexis/session/reset` — reset session + live
  dialogue engine.
- Same three as OpenAI tools: `session_state`, `session_fact`,
  `session_reset`. Dialogue tool accepts `model_id` and syncs with
  the unified store.

## Store / persistence

`SessionStore`: LRU-bounded (64 sessions), keyed by
(model id, session id) — different model ids never leak state into
each other. Optional disk persistence: `ApiConfig.session_dir` or
env `KEIMKERN_SESSION_DIR`; per-session KEIMSES1 files (CRC-32,
atomic tmp+rename, sanitized filenames, fail-closed caps on load;
corrupt files restart fresh). Evicted sessions persist before drop.

Serialization: KEIMSES1 (dialogue snapshot, Chimera blob,
absorbed prefix ≤ 64 KiB tail, facts, TTT/JEPA blobs ≤ 8 MiB,
counters) with CRC-32; truncation/corruption/trailing bytes refuse.

## Honest limits

- Absorbed-prefix matching is longest-common-prefix: a rewritten
  history steps past the divergence point; the recurrence is
  approximate memory and is never rewound.
- Token accounting for generated turns is delta prompt tokens +
  generated tokens (the final stop token may not be stepped).
- TTT/JEPA blobs are carriers only in this round — bridge/predictor
  owners do not yet write them from the API path.
- Seeded flagship experts are not yet hosted in the API process;
  the generated side is KeimKern core. Expert sessions join the same
  carrier (their TTT bridge state is the `ttt_blob`).
- `orion-synthexis-pseudo` shares the session key space by model id
  as sent; use the same model id + session id to share state across
  pseudo-only and full-cascade calls.
