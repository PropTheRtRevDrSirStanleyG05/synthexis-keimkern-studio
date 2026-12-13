# Craft Anything — integration plan (later, not in this release)

Status: **plan only** (Stanley, 2026-12-12). No Craft Anything code ships in
v0.2.0. This document records the intended integration so it can be built
next round without re-deciding scope.

## What it is

ArtCraft / Craft Anything (StoryTeller AI) is a clean-room build tool: it
ships no AI itself and drives an existing coding agent to build software.
Verify upstream licence, repo state, and API surface before implementation;
do not vendor code until that check is done and recorded.

## Intended fit in Orion-Synthexis

- Craft Anything becomes a harness surface, not a model: pseudo-AI tiers and
  the seeded experts remain the intelligence; Craft Anything orchestrates
  build tasks through the existing tool sandbox / MCP layer.
- Requests route through the same cascade (`orion-synthexis` API id, shared
  Chimera/session state): pseudo-AI answers what it can exactly, tool calls
  run sandboxed and verified, seeded experts escalate only on low confidence
  with compact-IR requests.
- Generated artifacts are verified by execution (tests/type checks) before
  being presented, consistent with the verifier-gated self-improvement loop.

## Planned steps

1. Verify upstream licence/repo/API; record findings in this doc.
2. Adapter seam: trait wrapping Craft Anything invocation behind the tool
   sandbox (allowlisted argv, no network unless explicitly enabled).
3. GUI panel + API endpoint/tool schema with tier attribution.
4. Bench: build-task suite, expert-wake rate, verification pass rate.
5. Docs + release notes update; ship only after Stanley's go-ahead.

## Non-goals for the first integration

- No bundled third-party model weights; seeded models remain user-seedified.
- No autonomous publishing/pushing from the harness.
