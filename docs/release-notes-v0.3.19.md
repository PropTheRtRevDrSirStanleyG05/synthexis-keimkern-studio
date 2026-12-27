# Synthexis KeimKern Studio v0.3.19

Craft Anything harness integration, Pseudo-AI recall for the
escalated tiers, and STANBEYOND Spark in the Craft engine
catalog. Validation-only; not production-ready. No benchmark
run for this release; targeted test evidence below.

## Craft Anything integration

ArtCraft's Craft Anything (upstream storytold/craft-anything
fa670de, v0.8.0, MIT OR Apache-2.0) is integrated as an
optional sidecar harness surface, not bundled or vendored:
discovery (env, bundled beside the executable, PATH),
doctor/commands, an MCP stdio client, and rebuild jobs
(Study -> Build -> Check -> Ready) with Clean room as the
default and Deep mode refused without explicit
acknowledgement. Project state (craft.json, inbox, checks,
app) is parsed with bounded, symlink-safe reads; questions,
approvals, cancellation, status, and logs surface in the GUI
panel and the API/tool schema (confirm-gated mutations).
An explicit configure action can point Craft Anything at the
local Orion-Synthexis OpenAI-compatible backend with a
timestamped backup; foreign configuration is refused.

## Pseudo-AI recall

Tier 2 (No-Auth/BYOK APIs) and Tier 3 (local GGUF) can now
recall Tier 1 mid-answer through the bounded `pseudo_recall`
protocol (calculate, retrieve, code_verify, memory,
structured, general): OpenAI tool_calls with a text-marker
fallback for Tier 2, marker generation segments for Tier 3.
At most 4 attempts per answer, duplicates rejected, malformed
requests count against the cap, and every recall is attributed
in response metadata. Tier 2 private-memory recall stays
refused unless context sharing is explicitly enabled, and the
escalation disclosure states that recall requests/results are
sent to the provider.

## STANBEYOND Spark engine

The Craft engine catalog lists Unity, Unreal, Godot, Rust,
and STANBEYOND Spark side by side; Spark is additive and no
existing engine was replaced. Spark discovery uses
`KEIMKERN_SPARK_BIN`, the KeimKern engine store, then PATH.
Downloading the pinned Spark v0.1.2 release asset is explicit
and confirm-gated (HTTPS GitHub allowlist, size cap, atomic
write, never auto-run). Rebuilds can target Spark with a
structured brief and project scaffold (stanbeyond-1 project
JSON, Lua + STANBEYOND Basic, dropdown/checkbox event rows,
no node graph, MCP check step).

## Verification and caveats

Targeted suites: craft 24/24, pseudo_recall 4/4, escalation
7/7, API 70/70; `cargo check --all-targets` exit 0. Real
craft-anything-cli and Spark binaries, a real Clean-room
rebuild, real Tier 2 provider tool_calls, real GGUF marker
emission, and GUI/device behavior are not yet live-tested;
evidence is fixture/fake-sidecar based. The matching Craft
Anything upstream Spark change remains a local branch and is
not part of this release.
