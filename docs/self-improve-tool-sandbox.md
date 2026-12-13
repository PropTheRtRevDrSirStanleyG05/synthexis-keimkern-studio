# Self-improvement loop + tool sandbox/MCP

Local-only. Two standalone modules (std only, no crate deps), built
while `lib.rs`/`combined.rs`/`cascade.rs` were under parallel edit —
they are **not yet wired into lib.rs**; wiring is three lines (below).
BPE and the full Chimera stack are untouched.

- `src/self_improve.rs` — verifier-scored successes → distillation
  records → cascade tiers learn from expert answers.
- `src/tool_sandbox.rs` — isolated tool execution, MCP
  client/server, verified-vs-pending ledger.
- `examples/self_improve_tool_demo.rs` — measured fixture + smoke;
  `--mcp-sandbox` runs the MCP server over stdio.

Standalone tests (green, this machine):

```
rustc --edition 2021 --test --cfg keim_standalone src/self_improve.rs  # 7 passed
rustc --edition 2021 --test --cfg keim_standalone src/tool_sandbox.rs  # 11 passed
rustc --edition 2021 --cfg keim_standalone examples/self_improve_tool_demo.rs -o /tmp/demo && /tmp/demo
```

## 1. Self-improvement loop

Pipeline, fail-closed at every gate:

```
candidate (expert/core/tool/human) + verifier verdict
  -> gate: passed AND score >= 0.8 (NaN rejected) AND answer passes
     refusal audit AND not duplicate AND not lower-scored conflict
  -> DistillationRecord (JSONL: prompt, answer, score, verifier,
     evidence, source, producer, seq, dedup_key, synthetic label)
  -> CascadeLearner updates: exact cache (byte-capped) / n-gram
     last-3-token suffix -> answer (share >= 0.75) / HDC token-set
     bundle (agreement >= 0.85)
query -> learned tier answers, or expert wake is counted and the
         caller wakes the expert and submits its verified answer back
```

Data rules honoured: only verified successes are stored; refusal
demonstrations in the answer are rejected and counted (pattern audit
— catches canonical refusal shapes, not a proof of absence); dedup by
normalised prompt+answer hash; a higher-scored verified answer
supersedes in the learner with both records kept in the JSONL
(auditable, never silent). Every record is labelled
"expert-generated, verifier-passed; not human ground truth" — this is
not bulk synthetic training truth.

### Measured fixture (synthetic, labelled)

24 expert Q/A taught through the gate (+3 injected bad candidates:
wrong answer, refusal with a passing verdict, duplicate — all 3
rejected), then a 108-query workload: 48 exact repeats, 24 suffix
variants, 24 token-set reorderings, 12 novel.

| metric | value |
|---|---|
| baseline expert wakes (no learning) | 108 |
| expert wakes after learning | 16 |
| **expert-wake reduction** | **85.2%** |
| tier hits | cache 48, ngram 20, hdc 24 |
| correct / wrong tier answers | 92 / 0 |
| learner resident | ~13.5 KB |
| distillation JSONL | 24 rows, 7,698 B, refusal audit 0 bad rows |

The 16 remaining wakes are honest: 12 novel queries plus 4
suffix-ambiguous variants ("water in celsius" ×2, "the solar system"
×2, n-gram share 0.5) that fail upward instead of guessing. This
measures mechanism on a synthetic fixture, not model quality; real
reduction depends on query repeat structure and verifier strength
(paradigms-planning: weak verifiers actively hurt — the gate is only
as good as the verdicts fed to it).

## 2. Tool sandbox + MCP + ledger

Ledger: every action is born **pending**; **verified** only after
execution succeeds *and* a post-check passes (exit 0; write re-read
hash match). Otherwise **failed** (ran, didn't verify) or **rejected**
(never ran). Re-resolution and evidence-free verification are errors.
`verified_output()` returns `None` unless verified, and non-verified
MCP results return `isError: true` — clients fail closed even if they
only check `isError`. `Ledger::counts()` feeds
`combined::AgentEntry.verified_claims/pending_claims`.

Sandbox: allowlisted argv-only commands (default echo/cat/ls/pwd/
head/wc/grep/true/false/sleep/printf), no shell ever, filesystem jail
(temp dir), timeout with kill, output caps with drain, cleared env.
On Linux with bubblewrap: `--unshare-all` (no network, own
pid/mount/user namespaces), host fs hidden except read-only `/usr`,
jail bound at `/work`. No bubblewrap + `require_namespace` (default)
= exec rejected, never silently downgraded. There is deliberately no
allow-network switch in v1. The existing `sandbox.rs` stays the
project-check runner; `mcp.rs` stays project-context tools.

Escape attempts refused pre-exec and ledger-rejected (tested):
non-allowlisted `rm`/`sh`/`curl`, path-qualified command,
`/etc/passwd`, `../` and nested traversal, shell metachars,
`$(...)`, `~/`, symlink-to-`/etc` read/write/exec. Timeout test:
`sleep 5` killed at 150 ms, status failed.

MCP: JSON-RPC 2.0 `initialize` / `notifications/initialized` /
`ping` / `tools/list` / `tools/call`, protocol `2025-06-18`, tools
before initialize refused (`-32002`), parse/method errors
`-32700`/`-32601`. Tools: `sandbox_exec`, `sandbox_read`,
`sandbox_write`, `sandbox_list`, `ledger_status`. In-process client
(`McpToolClient`) and line-delimited stdio (`serve_stdio`, demo
`--mcp-sandbox`) both tested. JSON is a small dependency-free
parser/serializer (depth-capped, surrogate pairs handled).

## Wiring (integrator, when lib.rs is free)

```rust
pub mod self_improve;
pub mod tool_sandbox;
// in render_core_lab, next to combined::agent_panel:
ui.group(|ui| {
    self_improve::self_improve_panel(ui, &self.self_improve_loop);
    tool_sandbox::tool_sandbox_panel(ui, &self.tool_sandbox);
});
```

Panels render `panel_lines()` (also the standalone/GUI stats surface).

## Limits

- Namespace isolation is Linux+bubblewrap only; elsewhere exec fails
  closed by default (cwd-jail-only exists but must be opted into and
  is labelled as such in every outcome).
- Arg validation is conservative: path-like args must be
  jail-relative; `--flag=value` values are validated as paths, so
  allowlisted tools with non-path `=` values containing `/` will be
  refused. Symlink check is canonicalise-ancestor (best-effort race
  guard, re-checked after mkdir for writes), not openat2.
- HDC tier recognises token-set reorderings, not paraphrases;
  n-gram tier needs an unambiguous last-3-token suffix. Both fail
  upward to the expert rather than guessing.
- Refusal audit is a pattern list over the answer only.
- Ledger is in-memory; persistence (JSONL append like distillation
  records) is future work.
- Not yet wired into lib.rs/API (parallel-edit contention); cargo
  build of the full crate was not run for this change — standalone
  rustc tests + demo are the receipts.
