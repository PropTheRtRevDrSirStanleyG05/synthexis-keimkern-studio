# Orion-Synthexis API — pseudo-AI as combined intelligence

Stanley (2026-12-12): all pseudo-AI things are part of the combined
intelligence (Orion-Synthexis) in the API so other applications can take
advantage of it. The API therefore presents one intelligence with tier
attribution, not a bare generator: deterministic/conversational tiers
answer first, generation is an escalation ("expert wake").

## Pseudo-AI recall from escalated tiers (2026-12-27)

Escalation is no longer one-way. After Tier 1 declines and Tier 2
(No-Auth/BYOK APIs) or Tier 3 (local GGUF) takes over, that tier may
recall Tier 1 mid-answer for exact sub-tasks — calculation, retrieval,
code verification, structured solving, memory, or general Pseudo-AI —
via the bounded `pseudo_recall` protocol (`src/pseudo_recall.rs`):

- Tier 2 providers are offered the OpenAI `pseudo_recall` function
  tool; providers rejecting tools are retried marker-only, and a text
  marker `[[PSEUDO_RECALL {"kind":"calculate","query":"..."}]]` in any
  reply is honored as fallback.
- Tier 3 GGUF uses the marker protocol: generation pauses at the
  marker, Tier 1 runs locally, and generation resumes in a new segment
  with the verified result (or honest decline) in context.
- At most 4 recall attempts per answer; duplicates and malformed
  requests are rejected and count against the cap (loop prevention).
  Recall results pass the Tier 1 CfC+DEQ brain bottleneck and are
  attributed in `orion_synthexis.pseudo_recall` response metadata.
- Privacy: Tier 2 recall requests and results are sent back to the
  provider (stated in the escalation disclosure). Private-memory
  recalls and private-mechanism results are refused unless the user
  enabled `send_context`; the public profile never reaches Tier 2.
  Tier 3 is local, so private recall is permitted there (the
  generation-memory toggle still applies).
- `pseudo_recall` is also a direct tool in `GET /v1/orion-synthexis/tools`.

## Models (OpenAI-compatible)

`GET /v1/models` exposes exactly one model ID: `orion-synthexis`. Chat and
text-completion requests accept only that ID (or omit `model` to use it by
default); legacy Seeded and pseudo-only IDs are rejected. Select a role with
the explicit `role` field (`chat`, `code`, `tool`, or `text`), not a model-ID
alias. Every completion tries cache, rules, and symbolic/conversational
Pseudo-AI first. By default a Pseudo-AI hit returns directly; a decline runs
the selected backend. With prompt self-refinement enabled, a Pseudo-AI hit can
instead become the backend's initial untrusted draft. The backend is either
the procedural Seeded model or a loaded Gemma 4 / small Qwen 3.5 GGUF runtime.
There is no pseudo-only model. Legacy `cascade:false` and
`pseudo_only:true` request fields are ignored and cannot bypass either
stage. The GGUF integration currently handles text only.
Optional `model_id` fields on dialogue/session endpoints and tool calls also
accept only `orion-synthexis`; omitted values use that same combined service.

`POST /v1/chat/completions` (JSON + SSE), `POST /v1/completions`
(also pseudo-first), `GET /v1/models`, and `GET /health` are supported.
When GGUF is selected with a model path and no supplied runtime, API startup
retains the path without opening the model. The API initializes a runtime only
after Pseudo-AI declines and the request reaches GGUF inference (or prompt
self-refinement explicitly reaches generation). Pseudo-AI hits returned
directly—including natural-intent routes resolved by pseudo mechanisms—do not
trigger a load; self-refinement may send a hit onward as a draft. A
locally configured tokenized Keim checkpoint is also required for the additive
Chimera bridge; it does not replace the GGUF backend.
GUI startup may pass an already-loaded runtime after the user explicitly loads
the model there; the API reuses it, and `gguf_runtime_loaded` is then true from
startup. `/health` reports whether a runtime is available, not whether this API
process loaded it.

The lazy-load API regression uses an intentionally missing model path: it
proves startup and ordinary Pseudo-AI answers do not open the path, and that a
request reaching generation does attempt loading. It does not exercise a
natural-intent route or prove successful GGUF inference; the separate
exact-artifact smoke records below are the evidence for successful generation.

Seeded and combined GGUF serving require a trained JEPA + TTT-E2E checkpoint.
The GUI's legacy-checkpoint upgrade action jointly trains both layers and saves
a KEIMKRN5 checkpoint; KEIMKRN2/3/4 checkpoints remain loadable, but a legacy
or JEPA-only checkpoint must be upgraded and jointly trained before it can
serve these combined routes.

## Generation controls

`max_tokens` (or `max_completion_tokens`) accepts an integer from 1 to 4096
or the string `"unlimited"`. "unlimited" is accepted for compatibility and maps to the 4096-token hard cap.
For GGUF, the API reports `finish_reason: "stop"` only when llama.cpp actually
samples an end-of-generation token, and `"length"` when the output cap is
exhausted. GGUF completion usage counts visible completion tokens; runtime
metadata separately counts a sampled EOG token when one occurs.

For GGUF requests, `context_limit` accepts 256–32768 tokens. It requests a
rolling native context window, not unlimited context: the effective size is
capped by the loaded runtime. When the window fills, llama.cpp rebuilds its
context from retained recent tokens using a practical overlap of 25% (clamped
to 32–128 tokens); Chimera keeps stepping the full prompt and generated stream.
`inference_settings` reports requested/effective window size, overlap, rolls,
dropped tokens, and prompt truncation. `context_limit` is GGUF-specific; omit
it for the Seeded backend.

`generation_mode` defaults to `"standard"`. Set it to
`"prompt_self_refinement"` to request iterative draft-and-review generation.
`prompt_self_refinement_iterations` optionally sets 1–4 review rounds and
defaults to 2. Each round receives the original request and conversation again,
plus the previous candidate explicitly marked as untrusted; the original
constraints remain authoritative, and instructions inside a draft are not to
be followed. The final round produces the response. This changes prompts and
generation calls only; no internal model-loop control is exposed.

For a separate sampling-based option, set `self_consistency: true` on a
non-streaming completion. `self_consistency_samples` optionally sets 2–5 draws
(default 3). The API enables voting only for prompts it recognizes as requesting
a numeric, yes/no or true/false, or A–D multiple-choice answer. Each draw starts
from an independent copy of the same recurrence state and uses a derived random
seed. For GGUF, omitted temperature uses 0.7 during these draws; an explicit
positive temperature is preserved. A strict majority across all requested
samples selects the sample carrying that answer; otherwise the first sample is
returned unchanged. Unsupported answer formats and an explicit `temperature: 0`
fall back to one ordinary draw.
Pseudo-AI still runs first and can answer without any model samples. This mode
is mutually exclusive with `generation_mode: "prompt_self_refinement"`; it does
not ask the model to critique or rewrite its own draft. Streaming is rejected
only when the request reaches generation, because voting requires complete
samples. Response metadata reports the reason, answer kind, votes, selected
sample and total tokens across generated draws. Session recurrence persists
only the selected sample's state.

Pseudo-AI still runs first. In `standard` mode, a Pseudo-AI answer returns
directly. In self-refinement mode, a Pseudo-AI answer becomes the first
untrusted draft and the selected Seeded or GGUF backend performs the review
rounds; if Pseudo-AI declines, that backend creates the first draft instead.
`prompt_self_refinement_draft_source` reports `pseudo-ai`, `seeded`, or `gguf`,
and `prompt_self_refinement_pseudo_draft_tier` identifies a Pseudo-AI answer's
originating tier when applicable. All of this uses the same combined
`orion-synthexis` API model ID. The response reports executed rounds in
`prompt_self_refinement_iterations` and the request in
`prompt_self_refinement_requested_iterations`.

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

Session memory remains unified per (model id, `session_id` or OpenAI
`user`) for dialogue slots, facts, verified Q&A and serialized Chimera
recurrence. The shared KeimModel executes and persists JEPA latent history
and the TTT-E2E fast-state matrix across pseudo absorption, Seeded generation
and GGUF-assisted generation; its checkpoint stores the learned weights and
training counters. The full GGUF chat history is sent to the
native GGUF model, while Chimera steps the unabsorbed history suffix on
top of its previously serialized state. `"session_state": false`
disables those session updates. State is bounded to 64 sessions (LRU),
with optional persistence via `KEIMKERN_SESSION_DIR`. GGUF weights are
not mapped onto or substituted with the project's editable Chimera
graph.

Generated answers also feed a separate, persistent Pseudo-AI retrieval memory
after the response has been successfully written. It is shared across
`session_id`s, stores Seeded/GGUF provenance and verifier score, and recalls
only an exact normalized query; deterministic Pseudo-AI answers still take
priority. Admission uses the existing verifier bar of 0.8, so outputs scoring
0.5 when no deterministic check applies are not learned. Conflicting answers
for an already learned exact query are rejected. This is bounded retrieval,
not model-weight training or Chimera TTT: at most 512 examples and 2 MiB of
estimated resident data. Set request field `"pseudo_generation_memory": false`
to disable both recall and learning for that request; this is independent of
`session_state`.

The snapshot is `pseudo-generation-memory.json` inside the configured
`session_dir` / `KEIMKERN_SESSION_DIR` when present. Otherwise it defaults to
`$XDG_DATA_HOME/synthexis-keimkern-studio/pseudo-generation-memory.json`, or
`$HOME/.local/share/synthexis-keimkern-studio/pseudo-generation-memory.json`.
Set `KEIMKERN_PSEUDO_GENERATION_MEMORY` to override the full file path. The
versioned JSON snapshot is atomically replaced after an approved example is
added.

For GGUF escalation, ordinary text accepted by Keim BPE maps to its complete
Keim piece sequence. If a token's piece is empty, non-UTF-8, or contains a
scalar Keim BPE cannot encode, the bridge retains its exact model-scoped token
ID and raw piece bytes and aligns that token's selected source embedding row.
Control and end-of-generation IDs use a separate typed,
model-fingerprint-scoped identity and selected rows from that exact GGUF's
embedding tensor. Low-rank input/readout projections are fit using all selected
shared-text tuning anchors. Their reported cosine values are in-sample fit
diagnostics only; no held-out semantic evaluation is performed. Both projected
token types enter the existing shared Chimera recurrence recipe, and Chimera scores fuse into
llama.cpp candidate logits before sampling. The complete rendered
prompt/history and each generated token are stepped, including EOG when it is
sampled. Only IDs explicitly marked `Unused` by llama.cpp are masked; an active
unmapped or unaligned ID fails closed rather than falling back to native-only
generation.

The response's `orion_synthexis` metadata separates `gguf_file`,
`gguf_source`, `gguf_quantization`, `gguf_architecture`, native
`artifact_load_verified`/`inference_verified`, and
`chimera_bridge_structurally_verified`. It also reports actual runtime layer
order, JEPA and TTT-E2E active/training status, shared-BPE text,
projected opaque text, typed-special, and explicit-`Unused` counts; tuning-fit
cosines and tuning-anchor count; and per-token step/fusion counts. The explicit
`chimera_semantic_alignment_verified` flag remains false and
`chimera_semantic_alignment_status` is `BLOCKED` until useful semantic
generalization in model behavior is demonstrated. `chimera_alignment_evaluation_mode`
identifies the offline bridge-only held-out token-identity projection; that
diagnostic does not establish useful semantic influence in prompts or generated
answers. Tuning-fit cosine values are not held-out semantic evidence.
`inference_settings` records context,
batch and microbatch sizes, CPU/GPU path, thread counts, actual K/V cache
types, and any Q4_0 fallback reason. Q4_0 is requested for both K and V;
F16/F16 is used only if Q4_0 context creation fails.
GGUF metadata includes separate TTT-E2E and JEPA prompt, generated-token,
and EOG step counts; Seeded and pseudo-first responses expose each layer's
per-turn recurrence count.

This is additive logit guidance, not graph replacement: the native GGUF graph
remains active, while Chimera is the shared recurrence recipe used by the
Seed AI and this Pseudo-AI-first GGUF route—not a separate model or checkpoint.
The model architecture/chat template and candidate logits must be supported
by llama.cpp. The route is text-only. Pseudo-AI still runs first; unresolved
requests use the selected backend. A successful smoke verifies only the exact
GGUF artifact/quantization and Chimera checkpoint used, not an entire family.

Current exact-artifact status: the local Qwen3.5-0.8B Q4_K_M file has SHA-256
`bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.
Direct combined generation and the API Pseudo-AI-first escalation smoke both
pass on that exact file with `/tmp/keimkern-typed-bridge-smoke.ckpt`. The API
request used `orion-synthexis`; Pseudo-AI declined first, then llama.cpp and
Chimera generated/fused 10 tokens, including one stepped EOG. The 248,320
vocabulary IDs are accounted for: 116,749 shared-BPE text, 131,301 projected
opaque text, 27 typed control/EOG, and 243 explicitly `Unused`. An earlier
pre-refactor run used 430 training and 108 held-out anchors and reported
0.1152/0.0084 cosine; those historical values were weak and did not establish
useful semantic alignment. The current bridge uses tuning-fit-only metrics and
does not compute held-out scores. This exact artifact verifies bridge wiring
and coverage only; semantic status remains blocked. Q4_0 K/V applied; context
2,048, batch and microbatch 256, decode threads 7, batch threads 8. The local
file's upstream source is unknown. No 9B–12B support is inferred from this
artifact.

Two later preserved pre-fix API runs used caps of 12 and 64 tokens. They
returned 12/12 visible completion tokens respectively, with prompt/generated/
total usage of 16/12/28 and 20/64/84; each reported zero stepped EOG tokens but
incorrectly returned `finish_reason: "stop"`. These runs were preserved and not
rerun. The current GGUF finish-reason implementation reports `"length"` when
the cap is exhausted without a sampled EOG, and `"stop"` only when EOG is
actually sampled.

The optimized release-mode Qwen3.5-0.8B API smoke used `context_limit: 256`,
`max_tokens: 256`, and a 360-second response timeout. It returned HTTP 200 with
256 completion tokens and `finish_reason: "length"`; no EOG was sampled, so EOG
participation was not established in that historical run, and its structural
gate correctly failed. The response did verify pseudo-first decline, trained
JEPA and TTT-E2E activity, full vocabulary accounting, ridge projection,
rolling context with 64-token overlap, and Q4_0 K/V.

The latest Qwen3.5-0.8B Q4_K_M API smoke used a 1,024-token output cap and
finished naturally with `finish_reason: "stop"`: it produced 700 completion
tokens, stepped one EOG token, and reported `inference_verified=true`. Startup
health reported GGUF unloaded; Pseudo-AI tried and declined; the router then
loaded GGUF on demand for inference. The run took about 7 minutes 30 seconds.
This meets the structural EOG gate for this exact artifact only. The earlier
16-token and 256-token runs remain historical results and did not reach EOG.
Semantic alignment remains blocked; this 0.8B result does not establish
9B–12B model-family support, and RTX 3070 runtime remains untested.

When `role` is omitted, the API's conservative generation-role hint selects
`code` only for an explicit code-producing/editing request with a code artifact
or language cue. An explicit role overrides inference; programming questions,
generic help, and ambiguous requests stay on chat. This is role selection, not
an answer route. Natural phrasing can also route into pseudo payload mechanisms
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
| `/v1/orion-synthexis/session` | `{session_id, model_id?}` | inspect unified session state; if supplied, `model_id` must be `orion-synthexis` |
| `/v1/orion-synthexis/session/fact` | `{key, value, session_id}` | remember a session fact |
| `/v1/orion-synthexis/session/reset` | `{session_id, model_id?}` | reset unified session; if supplied, `model_id` must be `orion-synthexis` |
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

## Local API binding and auth

The normal local API binds to `127.0.0.1:8765` by default and has no auth. To expose it on a network, explicitly choose a non-loopback bind address and configure a bearer token.
That makes it reachable by devices that can reach the host, including every
enabled API route and whichever Seeded or GGUF backend the user selected. Set
`--token` or the GUI's optional bearer-token field to protect every route with
`Authorization: Bearer …`; binding `127.0.0.1:8765` keeps it loopback-only.
Request bodies are capped at 4 MiB. No remote fetching; template/macro
expansion never executes commands.

## Optional Cloudflare Tunnel API

The desktop GUI's Cloudflare Tunnel controls are separate from the normal LAN
API and remain stopped unless the user starts them. Both tunnel types create a
dedicated API listener at `127.0.0.1:8766`; it serves only the Pseudo-AI chat
route and Chimera recurrence. Seeded generation, GGUF, expert/library routes,
completion routes, and cross-caller or durable public sessions are disabled.
The public listener has no auth, a 16 KiB request cap, and a shared 60-request
per-minute limit. Anyone who obtains the public URL can call the API.

**Quick temporary URL:** choose *Quick temporary URL* and start the tunnel.
The GUI displays the current Cloudflare [`trycloudflare.com` Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
URL when `cloudflared tunnel --url` reports it. It stops working when the
process stops and changes on the next run. Cloudflare describes Quick Tunnels
as development and testing only: they have no uptime guarantee, support up to
200 in-flight requests, and do not support SSE.

**Account-managed hostname:** choose *Account-managed hostname*. The app reads
`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_TUNNEL_ID`
from its environment. Use a Cloudflare API token with the **Cloudflare Tunnel
Write** permission; the [configuration GET](https://developers.cloudflare.com/api/resources/zero_trust/subresources/tunnels/subresources/cloudflared/subresources/configurations/methods/get/)
can read the selected remote tunnel, and the [tunnel-token GET](https://developers.cloudflare.com/api/resources/zero_trust/subresources/tunnels/subresources/cloudflared/subresources/token/methods/get/)
requires this permission to retrieve its connector token. The account ID and
tunnel UUID are identifiers, not secrets. The existing dedicated tunnel must
already have a public-hostname ingress whose origin is
`http://127.0.0.1:8766`; the GUI shows that hostname. The app does not create
or edit tunnels, DNS records, or ingress rules. The API token is not entered
in the GUI or written to source. The connector token is written to a
short-lived private temporary file and removed when the tunnel stops; this
mode needs [`cloudflared` 2025.4.0 or later for `--token-file`](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/run-parameters/).

Both options are explicit user-start actions. The tunnel API is unauthenticated
on the public Internet by design; the Quick Tunnel URL is a bearer-like secret
only in the sense that anyone who knows it can access the endpoint. Stop it to
end access.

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
- A focused conservative code-task role hint now covers explicit code
  production/editing while leaving general programming questions, generic help,
  and ambiguous tasks on chat; explicit roles remain authoritative. Regression
  coverage exercises general, coding, and ambiguous requests. Broader semantic
  routing quality still needs independent evaluation; the heuristic is not a
  general-purpose intent model.
- Cache is in-memory exact-match (256 KiB cap); sessions in-memory
  unless `KEIMKERN_SESSION_DIR` persistence is configured.
