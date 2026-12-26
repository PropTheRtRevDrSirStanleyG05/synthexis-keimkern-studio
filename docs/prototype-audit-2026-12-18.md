# Prototype audit — Chimera Layers + Pseudo-AI tier (2026-12-18)

Stanley: "nothing in the Chimera Layers or Pseudo-AI tier to just be
prototype level by time we finish this next update", plus fix the
full-suite caveat (parallel tmp-path flakes, re-run post-fix).

## Bar used

A component counts as production-level for this audit when it is:
(1) declared in the crate and reachable from a real surface (GUI, API,
cascade, trainer, or conductor — not dead code), (2) covered by
in-tree tests that run in `cargo test`, (3) input-guarded / fail-closed
where it parses or persists, (4) persistent where its state is meant to
survive (checkpoint/snapshot/session), and (5) honestly bounded in docs
(bounded/noncanonical variants say so; no parity or quality claim
beyond measured numbers). Capability limits are not prototype-ness:
a bounded exact mechanism that declines outside its slice is shipped
behaviour, not a stub. There is no `todo!`/`unimplemented!` in
production code (grep-verified; the only `todo!()` is generated
boilerplate text in `pseudo_everywhere::boilerplate`).

## Caveat fix: parallel tmp-path flakes

Root cause: ~38 test temp paths were keyed only by
`std::process::id()`, a fixed name (`keimkern_test.ckpt`,
`keim-brain-test`, …), wall-clock seconds (`now_unix()`, fixture
`{now}`), a reusable tag, thread name, or — worst — a freshly
constructed `AtomicU64::new(0)` that always yields 0. Parallel tests
in one process (and stale leftovers from prior runs) collided on
those paths; sampled failures passed isolated, matching the flake
signature.

Fix: `src/test_support.rs::unique_temp_path(name)` (pid + process-wide
atomic counter + nanosecond time, extension-preserving) and every
collision-prone test path routed through it (agent, agent_memory,
api, community_knowledge, eval_harness, gguf_runtime, keimkern,
library, lowram_coding, native_export inline equivalent — it also
compiles standalone via the example — pseudo_brain, public_ota,
seedify, teacher, update_channel). Paths already carrying a static
counter or nanosecond nonce were left as-is. A dedicated test spawns
8 threads × 64 calls and asserts 512 distinct paths.

Full-suite re-run post-fix: **`cargo test` exit 0 — 1199 passed /
0 failed / 1 ignored** (lib, 1200 tests, 407.95s; other targets
0 tests), up from 1152 passed / 39 failed / 1 ignored before the fix.
The one remaining failure in the first post-fix run
(`assistant_has_separate_q_and_a_and_coding_modes`) was the same
isolation class: `SeedCoreApp::default()` loaded the developer's real
saved chats, so a restored `last_user_message` failed a fresh-session
assertion. Under `cfg(test)` the app now uses empty in-memory chat /
contribution stores; production loading is unchanged.

## Gaps found and productionized in this audit

| Gap | Fix |
|---|---|
| `pseudo_everywhere.rs` (582 lines, unified attribution + code/memory/routing/training/agent mechanisms) was **not declared in lib.rs** — dead code, its 5 tests never ran in-tree, docs claimed GUI/API seams that did not exist | `pub mod pseudo_everywhere;`; live `TierRegistry` in API shared state recorded on every answer; `GET /v1/orion-synthexis/everywhere` (panel, markdown coverage, per-surface stats, mechanism/tier counts); GUI status line; API cascade test asserts the endpoint; docs corrected |
| SuLoRA module doc claimed "isolated reference only, not wired" — stale; it is wired via architecture → training (forward/backward/checkpoint) + GPU ROSA+SuLoRA with CPU fallback | Doc corrected to the real wiring |
| Combined-intelligence panel/doc still labelled "(prototype)" / "deferred registration" although wired into GUI | Heading and docs updated; honest mixing limit kept (whole-backbone selection is the shipped path; archive-tier mixing falsified, retest at entropy-4bit) |
| Architecture API named `is_in_current_prototype` / `matches_current_prototype`, GUI "Reset to runnable prototype", "RESEARCH PROTOTYPE" banner | Renamed to `is_in_current_build` / `matches_current_build`, "Reset to runnable preset", "BOUNDED RESEARCH BUILD"; capability honesty text kept and pointed at this audit |
| README "research prototype" | "bounded, clean-room research build" |

## Chimera Layers

| Component | Module(s) | Reachable via | Tests | Persistence | Verdict |
|---|---|---|---|---|---|
| State Matrix | `state_matrix.rs` | architecture draft → training forward/backward, GUI | 2 + architecture/training suites | checkpoint tensors (training) | Shipped, bounded project-defined variant, no Mamba parity claim |
| LIV convolution | `architecture.rs` + training mixer, `gpu_liv_backward.rs` | layer stack, GUI width control, GPU backward w/ CPU fallback | architecture 18 incl. LIV slot test | checkpoint | Shipped |
| TTT-E2E Hidden State | `ttt_hidden_state.rs`, `ttt_e2e.rs`, `ttt_bridge.rs` | keimkern/training, conductor bridge, API guard tests | 4 + 1 (large) + 7 | checkpoint; bridge state | Shipped, bounded analog, no canonical TTT-E2E claim |
| SuLoRA | `sulora.rs` | architecture → training, GPU ROSA+SuLoRA | 4 + architecture | checkpoint tensors | Shipped (doc fixed above) |
| ROSA | `rosa.rs` | architecture/training/ttt_e2e, GUI | 6 + architecture | checkpoint (schema v26 ordered tensors) | Shipped, bounded, not lossless RWKV-8 |
| Gated DeltaNet | `gated_delta.rs`, `gpu_gated_delta.rs` | training mixer + trainable tests, GPU | 9 | checkpoint | Shipped, bounded (no chunkwise kernels) |
| Titans neural memory | `pseudo_brain.rs`, `agent_memory.rs`, `keimkern.rs` | brain API/GUI/cascade, agent memory | brain 18, agent_memory 9 | `KEIMBRN1` checksum/atomic/fail-closed; agent memory store | Shipped |
| JEPA | `jepa.rs`, `jepa_bridge.rs`, `gpu_jepa.rs` | keimkern/training, conductor, API guard | 4 + 6 | checkpoint predictor state | Shipped; λ≈0.5 alignment adopted on measured PPL |
| Core/conductor | `keimkern.rs`, `training.rs`, `conductor_host.rs`, `combined.rs`, `session_state.rs` | GUI, API, cascade, conductor generation | 40 + 115 + conductor + 8 + 8 | checkpoints, session store | Shipped; mixing falsified at archive fidelity (documented, single-best policy) |

## Pseudo-AI tier

Every `pseudo_*` module plus conversational/natural-intent/cascade/
agent-memory/self-improve/skill-library/lowram-coding/entity-graph/
corpus/paradigms modules is declared, reachable (API and/or cascade
and/or GUI), and test-covered in-tree. Highlights of the check:

- `pseudo_brain` (Central Executive): 18 tests, persistence
  corruption/truncation fail-closed, input guards, API + GUI + cascade.
- `pseudo_ai`, `pseudo_tools`, `pseudo_symbolic2`, `pseudo_ir`,
  `pseudo_more_*`, `conversational`, `natural_intent`, `cascade`:
  API/cascade-wired, 7–22 tests each, resident-byte accounting in
  cascade, attribution on every answer.
- `pseudo_fluency`: wired through cascade (voice/paraphrase path),
  9 tests; reachable via cascade rather than a direct endpoint —
  by design, it post-processes cascade answers.
- `pseudo_ai_coding_tasks`/`pseudo_ai_coding_extra`: bounded
  deterministic templates included from `pseudo_ai.rs`; documented as
  practice helpers, not a general code generator. Shipped as bounded
  mechanisms, decline outside their slice.
- `paradigms_*`, `corpus_index/semantics`, `lowram_coding`,
  `self_improve`, `skill_library`: GUI/lib-reachable with tests and
  persistence where stateful; no dedicated API endpoint — they are
  app-surface features, and the API exposes their outputs through the
  cascade/brain/everywhere routes where applicable.
- `pseudo_everywhere`: fixed above (was the one true dead-code gap).

## Honest remaining limits (not prototype gaps)

- GPU TTT-hidden backward parity test is `#[ignore]`d
  (llvmpipe divergence; GPU path experimental, CPU fallback shipped).
  Physical RTX 3070 validation still needs Stanley's hardware.
- Conductor mixing loses to single-best at archive (3 bpw) fidelity
  even at 10,240 adaptation tokens; retest condition is
  generation-usable entropy-4bit+G128 experts. Whole-backbone routing
  is the shipped path.
- Novel long-form generation, novel code/debugging, multi-hop and
  opinion questions escalate past Pseudo-AI by design; authored-suite
  coverage numbers are slice claims, not LLM parity.
- Native Bonsai/Maple full exports are encoder-proven, not run
  end-to-end in-session (quota/throughput); BitNet generation verified.


## Addendum 2026-12-25 — full Chimera+TITANs

Supersedes the Titans/JEPA rows above where they conflict. Titans is now a
real Chimera layer (`src/titans.rs`: seeded base + low-rank residual SwiGLU
associative MLP, surprise-gated momentum write through both layers, learned
eta/alpha/theta gates, persistent tokens, MAL/MAG/MAC, exact backward
through the online write) in designer/trainer starter and KeimModel core;
RMA (`src/rma.rs`, Recurrent Memory Array) added; JEPA kept first-class with
EMA target + SIGReg in core and trainer; brain Titans writes w1+w2
(KEIMBRN2); core LIV gained B/C/x projections; SuLoRA top-r reconciled;
KEIMST5/KEIMKRN9/checkpoint-v34 with back-compat reads. Remaining honest
limits: TTT meta-training Titans/RMA Hessian is zero (first-order
linearization), JEPA auxiliary not in meta-gradient path. Lock Skill Titans
integration and the formal `ChimeraState`/`TierWeights` boundary were
completed later on 2026-12-25; see docs/cognitive-stack.md Part A (4/4).
