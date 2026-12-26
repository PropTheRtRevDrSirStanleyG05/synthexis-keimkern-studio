# Unified session state — Chimera transferable pseudo ↔ real

Stanley (2026-12-12): "the Chimera Layers might even be transferable
between the Pseudo-AI and Real-AI which would be useful since I
intend them to use the same API under the same API ID."

Implemented: one `UnifiedSession` (`src/session_state.rs`) per
(model id, session id) under the same API model id
(`orion-synthexis`). Pseudo tiers and generated tier read/write the
same state; neither side starts cold.

## What is shared

- **Chimera recurrence** — serialized `KeimState` (KEIMST6 (CRC; KEIMST1-5 load): matrix
  fast-state per effective layer, LIV conv history, ROSA masks,
  conditioning, alpha gates, TTT-E2E fast-state matrix, JEPA latent
  history, and bounded Titans residual/momentum/surprise gate; cfg
  fingerprint validated, fail-closed on mismatch/corruption). KEIMST1–4
  remain loadable; Titans state initializes cold from an older snapshot.
  The seeded SwiGLU projection is Tier 2 only; public/Tier 1 and raw-GGUF
  API sessions synchronize the shared state without executing that projection.
  Pseudo turns absorb into the shared state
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
- **Entity/event graph** — explicit local assertions as
  `(subject, relation, object, polarity, valid_at, source, recorded_at)`.
  Claims are append-only up to 256 per session; contradictory values or
  support/refute pairs for the same subject/relation/time bucket are kept
  and marked conflicted. Same-source duplicates are idempotent. Querying
  is case-insensitive exact matching, not entity extraction or inference.
- **JEPA + TTT-E2E execution** — both layers run in the shared
  `KeimModel` path. Pseudo absorption, Seeded generation, and the
  combined GGUF route persist recurrence state and report actual layer
  steps. The checkpoint stores their learned parameters and optimizer
  step counts; the session stores per-conversation recurrence state.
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
- `POST /v1/orion-synthexis/session/graph` `{action: "assert"|"query", ...}`
  — add an assertion (`subject`, `relation`, `object`, `polarity`, `source`,
  optional `valid_at`) or query exact filters. Queries return provenance and
  conflict indices. The equivalent `session_graph` tool is available via
  `/v1/orion-synthexis/tools/call`.
- `POST /v1/orion-synthexis/session/reset` — reset session + live
  dialogue engine.
- Same session operations as OpenAI tools: `session_state`, `session_fact`,
  `session_graph`, `session_reset`. Dialogue tool accepts `model_id` and syncs with
  the unified store.

## Store / persistence

`SessionStore`: LRU-bounded (64 sessions), keyed by
(model id, session id) — different model ids never leak state into
each other. Optional disk persistence: `ApiConfig.session_dir` or
env `KEIMKERN_SESSION_DIR`; per-session KEIMSES3 files (CRC-32,
atomic temp-file replacement, SHA-256-derived filenames, fail-closed caps on load;
corrupt files restart fresh). Evicted sessions persist before drop.

Serialization: KEIMSES3 (dialogue snapshot, Chimera blob,
absorbed prefix ≤ 64 KiB tail, facts, TTT/JEPA blobs ≤ 8 MiB,
counters, graph payload ≤ 1 MiB, and the serialized `ChimeraState`
recurrence bus blob) with CRC-32; truncation/corruption/trailing
bytes refuse. KEIMSES1 session files remain readable and load with an empty
graph and no bus; KEIMSES2 files remain readable and load with no bus;
subsequent persistence writes KEIMSES3. The bus blob is `KEIMBUS1`
(see `src/chimera_state.rs`); session attribution and the `session_state`
tool expose its byte length, revision, last tier, trace count, and absorbed
token count.

## Honest limits

- Absorbed-prefix matching is longest-common-prefix: a rewritten
  history steps past the divergence point; the recurrence is
  approximate memory and is never rewound.
- Token accounting for generated turns is delta prompt tokens plus
  generated tokens. The combined GGUF response separately reports
  TTT-E2E and JEPA prompt, generated-token and EOG recurrence steps.
- Seeded flagship experts are not yet hosted in the API process;
  the generated side is KeimKern core. Expert sessions join the same
  carrier (their TTT bridge state is the `ttt_blob`).
- The API exposes only `orion-synthexis`; Pseudo-AI-first and generated
  calls share session state under that combined model ID and the same
  `session_id`. Legacy pseudo-only model IDs are rejected.
- Graph `valid_at` values are opaque exact-match time buckets (ISO-8601
  instants are recommended). The graph does not infer interval overlap,
  entity aliases, or facts from prose, and it is not automatically added to
  the generation prompt; callers query it explicitly. Without a configured
  session directory, state is local in-memory for that server process.
