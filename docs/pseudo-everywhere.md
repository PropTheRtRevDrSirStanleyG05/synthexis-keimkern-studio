# Pseudo-AI everywhere — hybrid Pseudo-AI/Real-AI engine

Stanley (2026-12-12): "Basically want Pseudo-AI everywhere, making this
the most advanced hybrid Pseudo-AI/Real-AI Engine." Pseudo tiers are
part of the combined intelligence (Orion-Synthexis): deterministic /
retrieval / template mechanisms answer first on every surface, real
generation is an escalation ("expert wake"), and every answer carries
tier attribution. Inactive experts cost zero RAM/VRAM; pseudo tiers
cost kilobytes.

## Architecture

```
request (any surface)
  → cache → rules → pseudo-AI → conversational → ngram/ROSA → HDC
  → retrieval → JEPA gate → KeimKern core → seeded experts (1–2B active)
  every exit: Attribution { surface, tier, mechanism, confidence,
                            expert_wakes, resident_bytes, latency }
  TierRegistry: per-surface coverage, wakes saved, mechanism counts
```

Unified accounting: `src/pseudo_everywhere.rs` (`Surface`,
`Attribution`, `TierRegistry`, markdown/panel/JSON export). API returns
the same attribution shape (`docs/orion-synthexis-api.md`); GUI panel
renders `TierRegistry::panel_text()` + markdown table.

## Surface audit

| Surface | Existing pseudo tiers | Gap found → implemented |
|---|---|---|
| Chat | cascade cache/rules/pseudo/conversational/ngram/HDC/retrieval (`cascade.rs`, `pseudo_ai.rs`, `conversational.rs`) | unified attribution registry |
| Code | low-RAM repo index, lint/format/typecheck oracles, test-output parse, patch sandbox (`lowram_coding.rs`, `pseudo_ai.rs`) | sort-imports, identifier rename, boilerplate skeletons, error explanation lookup, regex check |
| Tools | adaptive intent→tool, slot filling, chaining, retry/fallback/verify (`pseudo_tools.rs`), sandbox/MCP ledger | — (complete) |
| Search | BM25, extractive cited web summaries, contradiction flags | — (complete) |
| Memory | Titans+HDC agent memory, retrieval dialogue, self-improve cache | fact store: dedupe, contradiction flag, expiry prune, exact recall |
| Routing | cascade JEPA gate, mixing policy single-first/blend-on-need | cost-aware cheapest-tier router; per-surface coverage stats |
| Seedify | exact seed screening (JEPA rejected there, measured), tier policy | tier recommender (native/flagship/archive + source-quant warning), sensitivity bpw allocation (MLP>embed>attention) |
| Training | verifier-gated self-improvement, distillation labeling | dataset dedupe (shingle Jaccard), refusal-pattern audit (flag, never silent-drop), curriculum ordering |
| GUI | combined panel, tier labels in seedify panel | registry panel text + coverage table (render seam) |
| API | Orion-Synthexis cascade + explicit pseudo endpoints/tools, attribution, counters (parallel round) | surface field in unified attribution shape |
| Agents | planners (A*/HTN), rule engine, sandbox, persistent memory | task checklists (bugfix/feature/release) with progress/next |

## Measured

- Tests: `pseudo_everywhere` **5/5** in-tree (registry, code
  transforms, memory facts, routing/seedify, training/agents), plus
  the API cascade test exercising `GET /v1/orion-synthexis/everywhere`.
- Bench (`examples/pseudo_everywhere_bench.rs`, synthetic mixed
  workload): 13 pseudo-resolved across all 11 surfaces, 2 expert wakes
  (open-ended chat/code), coverage table exported; dedupe 200→50 kept.
- Prior tier benches: pseudo cascade expert wakes 34→4; conversational
  coverage 83.3%, wakes 5/30; tool selection 10/10, wakes 2/10.

## Honest limits

- Synthetic/mechanism-shaped workloads; coverage on real traffic is
  integration + usage data, not claimed here.
- Natural-language intent routing into payload-shaped mechanisms is
  core/router work; pseudo tiers decline rather than force-fit.
- Wired 2026-12-18 (prototype audit): `pub mod pseudo_everywhere;` in
  lib.rs, live `TierRegistry` in API shared state recorded on every
  `Shared::record`, `GET /v1/orion-synthexis/everywhere` (panel text,
  markdown coverage table, per-surface stats, mechanism/tier counts),
  GUI status line. See docs/prototype-audit-2026-12-18.md.
- Pseudo tiers never execute code/tools; sandbox/MCP owns execution.
  Templates/macros expand only.
