# Natural intent routing into pseudo-AI payload mechanisms

Stanley (2026-12-12): pseudo tiers needed explicit shapes
(`spellcheck: ...`, `search: ...`, `classify k=v`) — natural phrasing
should reach the same mechanisms instead of waking a generated expert.

Implemented in `src/natural_intent.rs` (standalone, no crate deps):
a deterministic router that *rewrites* a natural request into the
canonical explicit shape an existing mechanism already accepts, and
reports intent, target tier, canonical shape, and confidence. It
answers nothing itself, executes nothing, and never invents a
payload — every route carries the user's own payload text verbatim.

## Wiring

- Cascade (`src/cascade.rs`): after direct pseudo + round-2 tiers
  decline (so canonical shapes and an active FSM session keep
  priority), `natural_intent::route` rewrites and re-dispatches to
  pseudo / round-2 / stateless dialogue summary+paraphrase / tool
  planner. Final confidence is `min(route, mechanism)` and must
  clear `pseudo_conf_min`; ablation switch
  `Thresholds::natural_enabled` (also gated by `pseudo_enabled`).
  `Cascade::natural_route` exposes the route for panels/diagnostics.
  One exception: explicit tool-scope routes (web search, weather,
  fetch, read-file, send-email; confidence ≥ 0.90) preempt direct
  pseudo, because local BM25 answering "search the web for X" with
  "no matches" is a scope error. Bare session follow-ups never
  route, so FSM/form sessions are not hijacked by ordinary replies.
- API (`src/api.rs`): a separate chat cascade, not a call through
  standalone `Cascade::ask` and not identical in ordering. It checks
  cache/rules, can preempt direct Pseudo-AI for a high-confidence
  explicit tool plan, then tries direct Pseudo-AI and `pseudo_more`
  before natural rewrite/re-dispatch (dialogue routes go to the
  session conversational engine). A miss continues to ordinary
  conversation and the configured generation/backend path. Successful
  route metadata uses `natural:<intent>:<mechanism>`;
  `POST /v1/orion-synthexis/route {query}` and tool `natural_route`
  return intent/target/canonical/confidence or the decline reason.
  The source audit did not establish the older claim that `pseudo_answer`
  and the verifier always resolve natural requests through this router.
- `lib.rs`: `pub mod natural_intent;`

Separately, the API uses `is_explicit_coding_request` as a generation-role hint when the request omits `role`. Explicit `chat`, `code`, `tool`, and `text` values remain authoritative. A clear code-producing/editing action paired with a code artifact or language context can select the code role; general programming questions, generic help, and ambiguous requests stay on chat. This hint selects a generation role only: it does not answer the request or force the Pseudo-AI mechanism router to accept it.

## Coverage (57 intents)

Round-1 pseudo: spell, grammar, lint, format-code, typecheck,
test-output, citations, extract (8 kinds), template, macro,
search-local, dictionary, knowledge-graph, calendar, contacts,
rule-engine, classify (k=v / "x is y" features / category payload),
json-validate (validity + value-against-schema), math (word
operators, percent, gcd/lcm, prime, fraction, solve, derivative),
units (long unit names, how-many), dates (weekday, days-between,
date shift), planner (grid path, HTN steps).

Round-2: anomalies, forecast, recommend, language, topics, kmeans,
pca, pagerank, shortest-path, ppm, program-synthesis,
regex-synthesis, sat, smt, tictactoe, expert-system, workflow, sql,
music, chemistry, edges, template-match, fingerprint, clean-csv,
chart, physics (projectile/pendulum/free-fall/orbit), fsm-dialogue.

Dialogue: summarize, paraphrase, forms (reminder/meeting).
Tools (plan only): web-search, weather, fetch-url, read-file,
send-email. Weather and latest-news routes require an anchored query
or request with a place/topic; incidental mentions do not create a
tool plan. Support-dialogue routing likewise requires an explicit
support prefix plus an issue keyword. Scope rule: bare "search for /
look up" follows pseudo_tools semantics (web plan); local BM25 search
requires an explicit local scope ("search my docs for ...").

Examples: "could you check the spelling of teh recieve?" →
`spellcheck: teh recieve?`; "classify this: outlook is overcast and
humidity is high" → `classify outlook=overcast humidity=high`;
"how many miles are in 5 kilometers" → `convert 5 km to miles`;
"find outliers in 1,1,50" → `anomalies: 1,1,50`.

## Confidence, fail-upward, anti-hijack

- Patterns are anchored imperatives / specific question forms after
  politeness wrappers ("could you please ..."), never bare keyword
  mentions. Payload shape is validated where the mechanism needs
  one (number lists, k=v pairs, JSON braces, 9-cell board, `a->b`
  edges, ISO dates, formulas); a verb without a usable payload
  declines.
- Candidates are scored (0.86–0.95 by pattern strength); the winner
  must clear `ROUTE_MIN_CONF = 0.80` and beat the best *different*
  intent by `ROUTE_MARGIN = 0.06`, otherwise it escalates.
  "Fix the spelling and grammar of ..." asks for two mechanisms and
  declines rather than silently choosing one.
- Discussion/meta ("what does spellcheck mean?", "explain how
  linting works", "write an essay about search engines"), negation
  ("don't spellcheck this"), hypotheticals, and multi-task
  ("... and then ...", except the sanctioned search→summarize tool
  chain) never route. Already-canonical shapes return `None`:
  direct tiers own them.
- Tool routes only plan, labelled `tool plan (not executed): ...`;
  execution stays sandbox/MCP-owned. Mention-only weather/news text
  is not routed as a request. Macro/template routes expand text only —
  "run git status" is not routed to a macro. Medical wording never
  routes to the expert system.
- The payload is data: once rewritten behind a canonical prefix,
  instruction-like text inside it is processed by the mechanism
  (spellchecked, extracted, summarized), never re-routed.

## Measured

Bench: `examples/natural_intent_bench.rs` (41-query natural workload
through the real cascade: 30 mechanism-answer, 3 tool-plan,
8 anti-hijack/open-ended must-escalate; pseudo on in both arms, so
the delta is routing alone):

- Natural OFF: correct 9/41, pseudo resolves 2, **expert wakes 37**
  (38 generation wakes incl. core).
- Natural ON: correct **41/41**, pseudo resolves 33 (30 mechanism
  answers + 3 labelled tool plans), **expert wakes 8** — exactly the
  anti-hijack/open-ended queries, correctly escalated.
- 33 routed intents fired across all four targets; pseudo tier
  resident 53,610 B in the bench registries. Latency ~2.0 ms/req
  under parallel host contention (gate seeding dominates; relative
  only).

Rerun with `rustc -O --edition 2021 examples/natural_intent_bench.rs
-o /tmp/nib && /tmp/nib`.

Tests: `rustc --edition=2021 --test src/natural_intent.rs -o /tmp/natural_intent_tests && /tmp/natural_intent_tests` —
7/7, including mention-only weather/support/news regressions and
positive request routes. Cascade natural-routing/ablation and API
chat/route-endpoint tests are separate crate-level coverage; the
current API lazy-GGUF regression is documented in
[`orion-synthexis-api.md`](orion-synthexis-api.md).

## Honest limits

- Pattern-based, English-only: paraphrases outside the pattern
  vocabulary decline and escalate (by design) until the core/router
  supplies intent labels. Coverage is broad, not semantic.
- One task per request; compound requests escalate instead of being
  split (except search→summarize tool chaining).
- Tool plans are not answers: weather/web/email routes resolve the
  *intent* without generation, but the user still needs the sandbox
  executor for the result. The bench counts them separately.
- Workload is synthetic and mechanism-shaped; real expert-wake
  reduction depends on traffic mix.
