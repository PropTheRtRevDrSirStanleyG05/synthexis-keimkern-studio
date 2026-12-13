# Orion-Synthexis API — pseudo-AI as combined intelligence

Stanley (2026-12-12): all pseudo-AI things are part of the combined
intelligence (Orion-Synthexis) in the API so other applications can take
advantage of it. The API therefore presents one intelligence with tier
attribution, not a bare generator: deterministic/conversational tiers
answer first, generation is an escalation ("expert wake").

## Models (OpenAI-compatible)

- `orion-synthexis` — full cascade: cache → rules → pseudo-AI →
  conversational → KeimKern core generation.
- `orion-synthexis-pseudo` — pseudo tiers only; declines with
  `orion_synthexis.escalated: true` instead of generating.
- `keimkern`, `keimkern-chat/-code/-tool/-text` — legacy ids, same
  cascade-first chat routing. Opt out per request with
  `"cascade": false`; force pseudo-only with `"pseudo_only": true`.
  Media parts always generate.

`POST /v1/chat/completions` (JSON + SSE) and `POST /v1/completions`
(completions generate directly), `GET /v1/models`, `GET /health`.

Every chat response carries attribution:

```json
"orion_synthexis": {
  "service": "orion-synthexis",
  "tier": "pseudo-ai",            // cache|rules|pseudo-ai|conversational|keimkern-core
  "mechanism": "symbolic-math",
  "confidence": 1.0,
  "expert_wakes": 0,              // 1 only when generation ran
  "resident_bytes": 12345,
  "bytes_touched": 12345,
  "latency_us": 42
}
```

Session state is unified pseudo ↔ real (docs/session-state.md):
one session per (model id, `session_id` or OpenAI `user`) carries
the Chimera recurrence, dialogue slots/pending form/topic, facts,
verified Q&A, and TTT/JEPA blobs. Pseudo turns absorb into the
recurrence; generation inherits it (prompt-delta only, no
double-stepping) and verifier-passed generated answers feed pseudo
memory. Opt out with `"session_state": false`. Bounded to 64
sessions (LRU); optional persistence via `KEIMKERN_SESSION_DIR`.
Chat attribution includes an `orion_synthexis.session` block.
Natural phrasing routes into pseudo payload mechanisms
(`src/natural_intent.rs`, docs/natural-intent.md): "could you check
the spelling of teh recieve?" resolves at the pseudo tier with
mechanism `natural:spell:spell`, zero expert wakes; discussion,
negation and ambiguous requests decline and escalate.

## Explicit endpoints

All `POST`, JSON in/out, same attribution block, `expert_wakes: 0`:

| Route | Body | Mechanism |
|---|---|---|
| `/v1/orion-synthexis/pseudo` | `{query}` | full pseudo-AI engine; `answered:false` = escalate |
| `/v1/orion-synthexis/symbolic` | `{query}` or `{expression}` | symbolic math / units / dates |
| `/v1/orion-synthexis/search` | `{query, documents[]}` | BM25 hits with scores |
| `/v1/orion-synthexis/templates` | `{name, slots{}}` | template/macro fill, never executes |
| `/v1/orion-synthexis/dialogue` | `{message, session_id}` | conversational tier turn |
| `/v1/orion-synthexis/verifier` | `{query, candidates[]}` | deterministic scores + `best_index` |
| `/v1/orion-synthexis/extract` | `{kind, text}` | emails/urls/ips/hex/dates/numbers/tags |
| `/v1/orion-synthexis/grammar` | `{text}` | rule grammar fix |
| `/v1/orion-synthexis/lint` | `{code}` | code-oracle lint |
| `/v1/orion-synthexis/validate` | `{value, schema}` | JSON-schema subset |
| `/v1/orion-synthexis/citations` | `{text}` | citation consistency |
| `/v1/orion-synthexis/summarize` | `{text}` | extractive summary |
| `/v1/orion-synthexis/intent` | `{query}` | intent + sentiment + topic |
| `/v1/orion-synthexis/tools/call` | `{tool, arguments}` | any tool below; arguments may be a JSON string (OpenAI tool-call shape) |
| `/v1/orion-synthexis/session` | `{session_id, model_id?}` | inspect unified session state |
| `/v1/orion-synthexis/session/fact` | `{key, value, session_id}` | remember a session fact |
| `/v1/orion-synthexis/session/reset` | `{session_id, model_id?}` | reset unified session |
| `GET /v1/orion-synthexis/experts` | — | seeded-expert library, header-only scan (no weights loaded): id/bytes/layers/hidden/mlp_only/conductor_compatible/runnable_via/run_command per expert |
| `/v1/orion-synthexis/experts/select` | `{expert_id?}` or `{query?, max_bytes?}` | single-best expert selection (explicit id > keyword > largest conductor MLP expert in budget); loads no weights |
| `/v1/orion-synthexis/route` | `{query}` | natural intent route: intent/target/canonical/confidence, or decline reason (routing only, never executes) |

`GET /v1/orion-synthexis/tools` returns OpenAI function-tool schemas
(`pseudo_answer`, `symbolic_math`, `extract`, `search_bm25`,
`template_fill`, `dialogue`, `verify`, `grammar_fix`, `lint_code`,
`validate_json`, `check_citations`, `summarize`, `classify_intent`, `natural_route`) so
other apps/agents can register Orion-Synthexis pseudo-AI as tools.
`GET /v1/orion-synthexis/tiers` lists tiers/mechanisms, resident bytes,
request and expert-wake counters, per-tier counts.

Verifier honesty: exact pseudo-answer match scores 1.0, containment
0.9, mismatch 0.1, citation issues 0.3, empty 0.0; when no
deterministic check applies it returns 0.5 labeled
`no-deterministic-check` — never dressed as certainty.

## Auth / binding (unchanged)

Localhost `127.0.0.1:8765` by default, no auth. Non-loopback bind is
refused without a bearer token (`--token`, `Authorization: Bearer …`);
the token guards every route including pseudo/tool endpoints. Request
bodies capped at 4 MiB. No remote fetching; template/macro expansion
never executes commands.

## Honest limits

- Seeded flagship experts are listed/selectable in the API process
  (header-only library scan, `--library DIR` / `KEIMKERN_LIBRARY_DIR`;
  docs/demo.md) but do not yet generate inside it; escalation tier is
  KeimKern core generation (`keimkern-core`, `expert_wakes: 1`).
  Selected experts run via their `run_command` (conductor-host /
  native-export). Waking a selected expert in-process is the
  remaining integration step.
- Pseudo/conversational engines are path-included into `api.rs`
  (standalone modules) until integration registers them in `lib.rs`
  and deduplicates with the cascade copies.
- Cache is in-memory exact-match (256 KiB cap); sessions in-memory
  unless `KEIMKERN_SESSION_DIR` persistence is configured.
