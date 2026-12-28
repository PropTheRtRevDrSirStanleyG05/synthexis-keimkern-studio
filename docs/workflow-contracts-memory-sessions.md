# Workflow contracts, project memory, and bounded sessions

> **Status:** candidate guidance for local workflow-feature design. These are recommendations, not claims that this repository already implements them. “Verified fact” labels refer only to the cited tool or documentation behavior; they do not certify project behavior.

## 1. Opt-in Interface-First Stubs contract phase

**Recommendation.** Make this an explicit, opt-in phase before implementation, not a mandatory ceremony. Adapt the depth of the contract to the task and selected model; do not impose a fixed model profile. Keep interface maps bounded to the touched boundary and nearby dependencies. Prefer a small diff and targeted checks over broad rewrites.

Write the intended public shape—names, inputs, outputs, errors, invariants, and compatibility constraints—before implementation. Stubs describe a proposed interface; they are not executable behavior and must not be presented as proof that requirements work. Mark unknowns visibly and leave them open until resolved, for example:

```text
INCOMPLETE — [what is unknown]; owner/next check: [ ]; evidence needed: [ ]
```

Use a requirement-to-proof map with explicit status and evidence:

| Requirement | Contract element | Proof required | Status / evidence |
|---|---|---|---|
| [requirement] | [signature or invariant] | [behavior test, integration check, or other suitable evidence] | INCOMPLETE — [not yet demonstrated] |

A compile/type check can establish limited structural facts, not runtime or user-visible behavior. **Verified facts:** Cargo documents `cargo check` as checking a local package and its dependencies without producing the final executable; Python’s typing guidance treats stubs as type-information files; TypeScript project references describe project dependency/build relationships. None of these sources says that a stub or compile-only check proves behavior.

References: [Cargo `check`](https://doc.rust-lang.org/cargo/commands/cargo-check.html) · [Python stub writing guide](https://typing.python.org/en/latest/guides/writing_stubs.html) · [TypeScript project references](https://www.typescriptlang.org/docs/handbook/project-references.html)

## 2. Derived progress and append-only decisions

**Recommendation.** Treat `PROGRESS.md` as a derived snapshot of current verified state, not an independent source of truth. Before updating it, check fresh `HEAD`, working-tree status, and the relevant source/test state. Derive claims from current artifacts and exact command/test evidence; include command, scope, result, and any limitations. Do not overwrite a dirty or concurrently changed progress document: inspect and reconcile it, preserving unclean work.

Keep `DECISIONS.md` and any ADRs append-only. Add dated entries for material decisions, including context, chosen option, consequences, and links/evidence. Correct an earlier decision by adding a superseding entry rather than silently rewriting history. Keep project-visible text privacy-safe: omit personal or sensitive background details, credentials, private user data, and unrelated identifying context.

**Verified fact:** ADR guidance is available through the ADR community site; Keep a Changelog specifies an organizing convention for a human-readable change log. The append-only policy and progress derivation above are recommendations for this workflow, not requirements imposed by those references.

References: [ADR](https://adr.github.io/) · [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)

## 3. Fresh session per bounded subtask

**Recommendation.** Start a fresh session for each bounded subtask when it improves focus, while keeping the task small enough to review. Pass a precise objective, exclusions, relevant contract/memory links, acceptance criteria, and required proof. Adapt work to the task and selected model; do not prescribe a permanent model setup.

Establish the exact base commit and working-tree state first. If using a worktree or other isolation, record its path, branch, base `HEAD`, and what it shares with the main checkout. Never assume a new worktree makes shared resources or external actions safe. Preserve all unclean or untracked work: inspect before touching, do not reset, clean, discard, or overwrite it. No unattended external actions or destructive cleanup; automation requires explicit approval for that specific action.

At handoff, report the exact files changed, base and resulting commit/status, commands and tests actually run with their outcomes, remaining `INCOMPLETE` items, and any unclean state. The recipient should independently verify the base, status, diff, and evidence before continuing; do not imply that unrun checks passed.

**Verified fact:** Git worktrees provide multiple working trees associated with one repository, with separate working directories and checked-out branches/commits. They do not by themselves establish that a task’s base, shared state, or handoff is correct; those checks are workflow recommendations.

Reference: [Git `worktree`](https://git-scm.com/docs/git-worktree)
