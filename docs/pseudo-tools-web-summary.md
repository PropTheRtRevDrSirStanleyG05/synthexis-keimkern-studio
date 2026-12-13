# Pseudo-AI adaptive tool-calling + web-search summaries

Stanley (2026-12-12): "Need Pseudo-AI methods for adaptive
Tool-Calling and making summaries from web search results too if we
don't already have them."

We had pieces (tool sandbox/MCP execution, BM25, extractive summary
in conversational.rs, citation checker) but no deterministic
tool-selection/planning layer and no search-result summarizer.
Implemented in `src/pseudo_tools.rs` (standalone, no crate deps),
wired into the cascade (`src/cascade.rs`: `#[path] pub mod
pseudo_tools`, router in `Thresholds::tools`, `Cascade::plan_tools`,
resident bytes counted in Tier::Pseudo). API seam functions
(`api_tool_definitions_json`, `api_plan_tool`, `api_summarize_web`)
return the `(json, tier, mechanism)` shape `src/api.rs` `call_tool`
uses — registration is two entries in `tools_list()` + two match
arms (`plan_tool`, `summarize_web_results`); api.rs was owned by a
parallel round during this work, so registration is documented
here rather than clobbering it.

## Adaptive tool-calling

- **Selection**: intent keywords/phrases per tool (phrase match
  0.9, keyword 0.75, description overlap weak, explicit name 0.95),
  ranked by adaptive score = intent × (0.5 + 0.5·reliability) +
  UCB exploration bonus. Reliability is a Beta(1,1) posterior over
  recorded successes/failures — a tool that keeps failing sinks
  below its fallback; untried tools get a small exploration bonus.
  Stats persist as tiny `tool success failure` text lines.
- **Schema slot filling**: typed params (string/int/float/bool/
  date/url/email/path/enum), argument extraction (explicit
  `key=value`, quoted strings, URL/email/date/number/path shapes,
  "search for X", "weather in X", "calculate X"), path-qualified
  validation errors, and `ToolSession`: pending call asks for
  missing required slots one at a time, invalid values rejected
  with the slot staying pending, `cancel` aborts.
- **Chaining**: explicit "A then B" / "A; then B" segments planned
  independently with `$prev` dataflow into text-consuming steps;
  implicit search→summarize chain ("search for X and summarize").
- **Execution policy**: `ToolExecutor` trait seam (sandbox/MCP/API
  owns actually running things). Retry only transient errors
  (timeout/429/503/…) on idempotent tools, deterministic backoff
  schedule recorded (100/200/400 ms); non-idempotent tools (e.g.
  send_email) never retry. Fallback tool tried on failure with
  args filtered to its schema. Result verification is
  deterministic: nonempty, no error markers, numeric shape for
  calculate, citations required for summarize_results. Every
  outcome records success/failure — that is the adaptation loop.
- **Declining**: below the intent bar (0.35) the planner returns
  no steps and the cascade escalates to core/expert. Novel
  requests are never force-fit to a tool.
- Builtin registry: web_search (fallback bm25_search), bm25_search,
  fetch_url (fallback web_search), summarize_results, calculate,
  weather, send_email (non-idempotent), read_file. Registering a
  new tool is one `ToolSpec`; re-registering replaces by name.

## Extractive web-search summaries

- **Dedupe**: normalized URL (scheme/www/tracking params/trailing
  slash stripped), then near-duplicate title+snippet (Jaccard
  > 0.85), keeping the longest fetched body.
- **Fetch seam**: `Fetcher` trait fills missing bodies;
  `html_to_text` strips script/style/tags and decodes common
  entities. Fetch failures keep the snippet — summary still works.
- **Scoring**: sentences from body (or snippet), BM25-style
  saturation over query terms with IDF across candidate sentences,
  plus centrality and lead-position bonuses; MMR selection
  (λ=0.7) with near-duplicate sentence suppression (Jaccard > 0.8).
- **Citations**: every summary sentence is verbatim from its
  source with a `[n]` marker and a source list (title — URL).
  Nothing is paraphrased, so the summary cannot hallucinate;
  declines (None) when no usable sentences exist.
- **Contradiction flagging**: sentence pairs from different
  sources sharing ≥3 content words with a negation flip, or
  differing numbers, are flagged quoting both sides with
  citations. The reader decides; the summarizer never silently
  picks a side.

## Measured

Bench: `examples/pseudo_tools_bench.rs` (10-query selection
workload incl. 2 must-decline, chain, slot session, adaptive
re-ranking, retry+chain execution, 6-result summary with duplicate
+ contradictions). Tests: `rustc -O --edition 2021 --test
src/pseudo_tools.rs` — 8 tests (selection/extraction, slot
filling/validation, chaining, adaptive re-ranking/stats,
retry/fallback/verify, summary dedupe/citations/contradictions,
fetch/HTML, API seam). Numbers in the commit report; rerun the
bench for current values on a quiet host.

## Honest limits

- Intent routing is keyword/phrase-based: paraphrased tool
  requests outside the registry vocabulary decline (by design,
  fail-upward) until the core/router supplies intent labels.
- Argument extraction covers common shapes; free-form multi-slot
  requests rely on slot-filling dialogue or explicit key=value.
- Contradiction detection is lexical (negation/numbers on shared
  words): it flags candidates for the reader, it does not prove
  logical contradiction, and subtle conflicts will be missed.
- Summary quality is bounded by snippet/body quality; extractive
  verbatim sentences can read choppily vs generated prose — that
  is the trade for zero hallucination and full attribution.
- Execution, web search, and fetching themselves live behind
  trait seams (sandbox/MCP/browser/API); this module decides,
  plans, verifies, and summarizes deterministically.

## MCP + web intelligence round (2026-12-12 21:17 PST)

Stanley: tool-calling, web-searching and MCP usage via tool calls
is where much of the pseudo-AI's intelligence comes from.

- **MCP discovery / schema adaptation** (`mcp_discover`): tools/list
  JSON (envelope, result, or bare array) -> ToolSpec namespaced
  `server__tool`; JSON-Schema type/format/enum/required/description
  -> ParamKind/choices/slot prompts; intents from tool-name words.
  Safety: idempotent only when annotations say readOnly and not
  destructive — unannotated tools are never auto-retried.
- **McpCatalog**: one adaptive router over builtins + all servers;
  `build_call` emits typed JSON-RPC tools/call (int/float/bool
  unquoted, namespace stripped); `parse_call_result` joins text
  content, honors isError and JSON-RPC errors, verifies;
  `execute_plan` chains through a transport seam with $prev
  substitution, per-step verification gate (a failed/unverified
  step stops the chain), stats recorded for adaptation. Execution
  itself stays sandbox/MCP-client owned.
- **Routing deepened**: name-word coverage (stemmed, capped below
  declared intent), required-slot-fill bonus (a tool whose required
  params the query supplies beats a same-intent tool missing slots),
  `rank_with_context` (recent success boost / failure penalty /
  same-server affinity / "via <server>" restriction).
- **Web query planning** (`plan_queries`): question scaffolding
  stripped, quoted phrases preserved as exact variant, fresh
  (year) / official / filetype:pdf / synonym / -negation variants
  only when signaled. `refine_queries`: too few results broaden,
  duplicate-heavy or contradictory results add official-source
  variants.
- **Credibility + synthesis** (`score_source`,
  `rank_by_credibility`, `synthesize_answer`): domain tiers
  (.gov/.edu/docs/wire/encyclopedia vs forum/clickbait), https,
  attributed-claim signals, reasons travel with scores; synthesis
  drops below-floor sources (counted, never silent), extractive
  cited summary, independent-domain numeric consensus, confidence
  from credibility + consensus - contradictions.

Measured: standalone tests 15/15 (8 prior + 7 new). Held-out bench
`examples/pseudo_mcp_web_bench.rs` (weather/calendar/db servers and
queries absent from tests): routing 4/9 builtins-only -> **9/9**
with MCP discovery, expert wakes 2/9 (the two open-ended declines),
query-plan and synthesis checks pass, catalog resident 6,189 B.
Bench caught two real routing gaps (builtin weather over MCP
forecast, create_event over list_events) — fixed generally via
slot-fill bonus + stemmed name coverage, with a regression guard
(name coverage capped below declared intent so bm25_search cannot
steal plain "search").

Limits: MCP transport/discovery fetch itself is the sandbox/client
seam (this module parses/plans/verifies); credibility is heuristic
triage, not truth; query planning is lexical; API registration of
`api_mcp_plan` is a match arm in api.rs (parallel round owns it).
