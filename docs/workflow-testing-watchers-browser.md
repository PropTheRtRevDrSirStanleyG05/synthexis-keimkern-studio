# Workflow testing, watchers, and browser verification — feature candidate

**Status:** The candidate now implements project-scoped Cargo/pytest discovery and fixed-argument test runs, plus opt-in post-edit checks for successful Harness writes/edits. Framework-specific replay capture, external filesystem watching, pre-commit hooks, and the proposed local-web browser workflow remain proposals. The native egui Plugins panel has a dedicated headless visual test in source; it is not a browser test.

## Native Plugins panel visual verification

`vendor/craft-anything/crates/ui-egui/tests/responsive_settings.rs` renders the actual Settings → Plugins modal with `egui_kittest`, at a small 2× zoom viewport and a desktop viewport. It checks that the pinned MCP profiles, source links, controls, and working-directory/environment fields remain inside the modal; it also verifies that example paths block Add/Test. Optional PNG captures are written only when `CRAFT_SETTINGS_SHOTS` is explicitly set. A successful initialize/tools-list report is exercised separately by the MCP client/server tests.

**Execution status for this candidate:** the focused visual test did not reach execution because unrelated concurrent compile errors remain in `engine/src/tools/artifact_rebuild_tools.rs:378` (E0282, untyped `None`) and `engine/src/tools/reverse_evidence_graph.rs:307` (expected `&str`, received `&Option<String>`). The workspace has recovered to about 25 GB free. Treat the source assertions as pending verification, not a pass. `cargo fmt -p craft-anything-ui-egui -- --check` also reports formatting differences in this test file and in `tests/smoke.rs:18`; leave unrelated formatting untouched.

## Existing engine browser integration tests

- The six website-capture tests and six sign-in lifecycle tests that were previously ignored are now ordinary engine tests; their assertions are unchanged, and a shared test mutex serializes use of browser profiles. They use local synthetic pages and temporary profiles. Run them with an installed Chromium configured through `CRAFT_ANYTHING_TEST_CHROMIUM` on a display-capable test host.
- The JavaScript app smoke test now uses a disposable synthetic Notes ASAR by default and accepts `CRAFT_SMOKE_PATH` when an explicit artifact is supplied. The no-desktop refusal test starts an isolated child with `DISPLAY` and `WAYLAND_DISPLAY` removed, so that check runs even on a desktop host.
- These are engine integration tests, not the proposed Harness-driven route/viewport, network-isolation, screenshot-baseline, and visual-diff loop described below.

## Evidence and policy labels

- **Verified tool behavior** summarizes what the cited upstream documentation says. It is not a statement that KeimKern invokes or configures that tool.
- **Recommended integration policy** is the proposed product behavior for a future implementation. It is not guaranteed by the upstream tools.

## Reproduction-first property-based and snapshot checks

### Verified tool behavior

- **proptest:** by default, a failing case is persisted under `proptest-regressions` and replayed before new cases on later test runs. The documented persistence mechanism stores a seed; the proptest documentation recommends checking persistence files into source control so other runners can replay cases. [Failure persistence](https://proptest-rs.github.io/proptest/proptest/failure-persistence.html)
- **Hypothesis:** failing examples are automatically saved and replayed from its local example database by default. A failure can also be manually replayed with `@example` or `@reproduce_failure`; the docs warn that the reproduce-failure blob is version-sensitive and recommend a concrete `@example` for durable correctness. [Replaying failures](https://hypothesis.readthedocs.io/en/latest/tutorial/replaying-failures.html)
- **insta:** `cargo insta review` interactively presents pending snapshot diffs for accept, reject, or skip. Its CLI also has explicit bulk-accept options, including `accept` and `test --accept`. [Cargo Insta CLI](https://insta.rs/docs/cli/)

### Recommended integration policy

- Offer reproduction-first checks **only when the relevant existing project tooling is already available/configured**: proptest, Hypothesis, and insta. Detect and report availability; do not install, update, or download packages/tools automatically. Do not add other property-testing or snapshot frameworks under this proposal.
- A failing property test is a reproducible failure only when the report identifies the failing test and includes the framework’s available replay evidence: proptest persistence/seed details and the retained regression artifact, or Hypothesis database/reproduction evidence and any emitted version-qualified blob. Preserve the exact command, exit status, framework/version when available, and concise failure output. Do not imply a seed alone is a portable guarantee: strategy changes may alter what a proptest seed produces, while Hypothesis reproduction blobs are version-sensitive.
- Snapshot checks compare current output to the committed reference and report a diff. A mismatch is evidence requiring review, not authorization to change the baseline. Never auto-accept, auto-update, or delete snapshots; never invoke bulk acceptance. A person must review and explicitly accept any intentional baseline change through the project’s normal workflow.
- Do not label a run “pass” if the relevant framework is absent, undiscovered, or its replay evidence cannot be collected. Report a limitation as inconclusive instead.

## Implemented Harness test and post-edit slice

- Project Tools can inspect Cargo/Python manifests and report `proptest`, `insta`, or Hypothesis dependency markers plus whether `cargo` or `pytest` is already on PATH. It does not install tools or claim that marker presence proves a test runs.
- The user can explicitly enable a per-project Rust or Python post-edit check. The project-local setting records the resolved executable path and SHA-256; a changed path or fingerprint blocks execution pending review. The fixed commands are `cargo test --workspace` and `pytest -q`, with a 20-minute limit and bounded output.
- Only successful Harness file writes/edits under the app folder and to supported source/test-configuration extensions can trigger an enabled check. The harness does not watch outside edits, install Git hooks, or rewrite snapshots. Enabling a stored check is the project-scoped consent for that exact executable and fixed command; ad-hoc test runs use the usual approval policy.
- These are generic suite runs, not framework-specific replay tools: the current implementation does not extract minimized property-test counterexamples, capture replay evidence, or accept/update snapshot baselines.

## Filesystem watcher and per-repository pre-commit proposal

### Verified tool behavior

- **notify:** it is a cross-platform filesystem notification library. Its documentation describes backend differences, missed/variable events, editor save patterns, and limitations such as network filesystem and WSL behavior; it advises watching parent directories for some replace-on-save cases. [notify crate](https://docs.rs/notify/latest/notify/)
- **Git hooks:** hooks are executable programs in the repository hooks directory (or configured `core.hooksPath`); non-executable hooks are ignored. A nonzero `pre-commit` exit aborts `git commit`, but Git documents that this hook can be bypassed with `--no-verify`. [Git hooks](https://git-scm.com/docs/githooks)

### Recommended integration policy

- A future filesystem watcher for external edits must be explicitly enabled by the user for the current repository/session. Watch only the project paths needed for selected checks; ignore generated/vendor/build trees by default. Debounce and coalesce event bursts, handle rename/replace saves, and provide a manual recheck because notifications may be missed or vary by filesystem. A watcher must not edit files, stage changes, or trigger an unbounded test loop. The current Harness post-edit trigger is not an OS filesystem watcher.
- Pre-commit integration must be separately opt-in and scoped to the individual repository. Never modify global Git configuration, `core.hooksPath`, or another repository’s hook. Never auto-install a hook; show the exact proposed hook and command, and require explicit approval before creating or enabling anything. Removal/disable instructions must be clear.
- Each check must use an explicitly approved executable **and its exact argument vector**. Resolve and display executable identity/path; do not pass user-controlled shell text to a shell or silently append commands, flags, environment overrides, or network access. A changed executable or arguments requires renewed approval.
- Check the content that would actually be committed, not merely the mutable working tree. Derive the target from the Git index/staged blobs; preserve unstaged edits, handle partial staging and renames, and avoid rewriting either index or worktree. If a tool cannot safely inspect the staged version (for example it reads different unstaged content), do not claim staged-content correctness: report inconclusive and do not block on that unsupported check.
- Only checks explicitly marked **required** by the user for this repository may block the commit. Optional checks, watcher results, unavailable checks, and checks that cannot determine the staged-content result must not block. Clearly show required check names and the reason for any block. A failing explicitly required check may return nonzero to Git; ordinary failure or uncertainty must not be silently converted to “required.”
- Never create a commit or push. Hooks may be bypassed by Git’s documented `--no-verify`; report that limitation rather than claiming enforcement or tamper-proof protection.

## On-demand, local-only Playwright browser verification

### Verified tool behavior

- **Visual snapshots:** Playwright Test can create a reference screenshot on its first screenshot assertion and compare later screenshots against it. Updating references is an explicit `--update-snapshots` operation. Rendering can vary by OS, browser/version, settings, hardware, and headless mode. [Visual comparisons](https://playwright.dev/docs/test-snapshots)
- **Network:** Playwright can monitor requests/responses and route, fulfill, modify, or abort requests. [Network](https://playwright.dev/docs/network)
- **Isolation/practices:** Playwright documents isolated browser contexts with separate cookies and storage, and recommends testing user-visible behavior and avoiding uncontrolled third-party dependencies. [Best practices](https://playwright.dev/docs/best-practices)

### Recommended integration policy

- Browser verification is **on-demand only**: run only when the user requests it or explicitly enables it for the current task. Do not run automatically after every edit or install browser/runtime dependencies. Use only already-installed Playwright and browser binaries; if unavailable, stop and report inconclusive rather than downloading dependencies.
- Target only an explicitly allowlisted loopback origin for the local app (`localhost`/`127.0.0.1` or `::1`, with an approved port). Bind the app to loopback, not a public interface. Enforce no external egress at the network boundary where possible; in-browser route interception/abort is defense in depth, not a substitute for an egress firewall. Block unapproved requests, redirects, WebSockets, and service-worker bypass paths; fail closed if a request cannot be verified as local. No external sites, external APIs, or third-party resources.
- Use a fresh, isolated browser context for each verification. Do not load saved browser profiles, cookies, credentials, or storage state. No logins, account flows, form submissions, purchases, destructive actions, or real/private data. Use synthetic/local fixture data only and navigate only to user-selected or explicitly approved routes.
- The user or task must select routes and viewports (or approve a clearly enumerated default set) before execution. Capture concise evidence: screenshots at each selected viewport/route, console errors, failed/blocked network requests and response status where available, and layout checks such as overflow/element visibility. Redact sensitive values from logs and do not capture secrets or personal data.
- Do not create or update visual baselines automatically. A missing baseline is **inconclusive**, not a pass; provide the candidate screenshot for human review. A visual diff is a failure only under an explicitly configured/approved comparison threshold; otherwise mark it inconclusive for review.

## Result semantics

Use distinct outcomes for every check and for the overall run:

- **Pass:** the approved check ran to completion against the intended inputs and its stated assertions succeeded. For property tests, include replay information when a failure occurs; passing random exploration is not proof of exhaustive correctness. For browser checks, identify the tested route/viewports and network boundary.
- **Fail:** an executed check produced a confirmed assertion failure, a reproducible property-test counterexample, an unapproved/non-loopback network request under the policy, or an approved browser assertion/layout/console condition was violated. Report the artifact and exact evidence. Only an explicitly required check can block a pre-commit action.
- **Inconclusive:** prerequisites or evidence are missing or unreliable—for example no existing test tool, unavailable browser, watcher event loss, stale/absent baseline, inability to execute against staged content, blocked local server, or incomplete route coverage. Do not convert inconclusive to pass; do not block a commit unless the user explicitly configured that exact check as required and its policy defines inability to verify as blocking.

## Principal safety risks

- Persisted property-test examples and logs can contain sensitive inputs; keep evidence local, minimize output, and do not transmit it without authorization.
- Snapshot acceptance can hide regressions or encode accidental/private data. Review diffs and keep baseline changes deliberate.
- Watchers can consume resources, react to generated files, or miss events; limit scope, debounce, stop cleanly, and surface watcher errors.
- Hooks execute code during Git operations and can be bypassed; exact command approval and repository scope are essential, and a hook is not a security boundary.
- Browser tests can leak data or cause side effects through navigation, form actions, redirects, service workers, or external requests. Loopback allowlisting, fresh contexts, synthetic data, no credentials, and external-egress denial are required safeguards—not a claim of absolute isolation.
