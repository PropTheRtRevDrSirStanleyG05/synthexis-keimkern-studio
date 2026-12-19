# Pseudo-AI Central Executive Brain

`src/pseudo_brain.rs` finishes the Pseudo-AI feature stack: one dense-f32
cortex (no seeded/PRNG weights in Tier 1, no attention, no KV cache,
resident under 2 MiB — measured by `CentralExecutive::resident_bytes()`)
that symbolic solvers, memories and search loops report latent facts to.
Exact symbolic tiers (Gate 0) stay authoritative; the brain routes,
remembers, searches and refines. It does not claim LLM parity.

## Components

| Mechanism | Implementation |
|---|---|
| Titans neural memory | Attention-free Memory-as-a-Layer SwiGLU MLP (64 hidden) after Gated DeltaNet, before JEPA; surprise-gated test-time write, momentum `S = ηS − θ∇ℓ`, forgetting `M = (1−α)M + S`; predictable inputs skip the gradient step |
| ESN + online RLS | Fixed sparse 64-unit reservoir, only readout trains; RLS forgetting λ=0.99, diagonal regularisation |
| CfC/LTC liquid | Closed-form continuous-time neurons, input-dependent time constants, no ODE solver |
| DEQ + compute scaling | One shared dense block, damped fixed point `z = 0.5z + 0.5f(z,x)`; budgets 3/8/24 by hypernetwork (cap 32) |
| Hypernetwork | Task embedding → CfC gate, DEQ budget, Titans gate, 4-way route (symbolic / pseudo-brain / seeded / GGUF); modulation only, never full matrices |
| Elastic widening | Orthogonal neurons added only after 3 consecutive verified high-surprise records, capped |
| Forward-Forward / predictive coding | Local prediction-error updates, negative phase for failed traces, no backprop graph |
| Teacher distillation | Verified traces only compile into RLS + Titans; 1:1 anchor replay (≤100 anchors); paraphrase recall by HDC bundle cosine |
| Verifier RSI / self-play | Propose → verify → promote only on pass + held-out regression guard; unverified updates prohibited |
| Contrastive negative memory | (context, failed action) repulsion buffer, capped 512 |
| Active inference | Ensemble-variance uncertainty → AnswerFast / RetrieveInternal / QueryTools / EscalateTier |
| Symbolic scratchpad | Exact arithmetic micro-calls injected into DEQ iteration 0 |
| JEPA-guided MCTS | UCB tree search over short branches, caller-supplied value head |
| Skill graph | Verified sequences abstracted into named macro-operators, recursive expansion, cycle-guarded |
| Multi-agent | Planner/Coder/Verifier/Ideator/Critic = fresh ChimeraState + role vector, shared weights |
| HDC blending | Bind + superpose distant concepts into a blended seed vector |
| MAP-Elites | Quality-diversity archive over (tone, structure) cells |
| Denoising rewrite | Iterative cliché masking/re-synthesis, ≤8 passes |
| Analogical transfer | Hook/claim/analogy/synthesis skeleton extraction + repopulation |

## Wiring

- API: `Shared::pseudo_more` consults the brain first (exact scratchpad,
  verified teacher paraphrase recall); brain bytes counted in
  `pseudo_bytes()`; attribution names the mechanism.
- Cascade: brain resident bytes counted in the Pseudo tier.
- GUI: Central Executive status line with measured resident KiB.
- Bench: `cargo run --release --example pseudo_brain_bench`.

## Honest limits

Small deterministic mechanisms with unit-measured behaviour (16 tests in
module). Novel long-form generation, open-ended reasoning and opinion
still escalate to seeded/GGUF tiers. Gap-closure percentages from design
discussions are hypothetical, not benchmark evidence.

## Production hardening

- Persistence: `save_state`/`load_state` (magic `KEIMBRN1`, FNV checksum,
  atomic tmp+rename, fail-closed on corruption/truncation/non-finite/
  dimension mismatch; round-trip + corruption tests).
- Input guards: `process_checked` rejects empty, >64 KiB, and NUL queries.
- API: `GET /v1/orion-synthexis/brain` (status/mechanisms) and
  `POST /v1/orion-synthexis/brain` `{"query": ...}` (routing decision,
  uncertainty, action, scratchpad, attribution; 400 on invalid input).
- Tests: 18 in-module tests; bench example prints decisions/sec,
  resident bytes, Titans update/skip counts.

## Answer bottleneck (2026-12-18)

Every Pseudo-AI Tier answer passes `CentralExecutive::finalize_answer`
before output — API cascade (cache/rules/pseudo-ai/conversational),
public cascade including the honest no-match answer, tool calls
(pseudo + conversational, structured payloads unaltered), the
standalone cascade (cache/rules/pseudo/ngram/HDC/retrieval), GUI
Assistant Pseudo-AI answers, and the eval predictor. Generated
core/expert answers are not Pseudo-AI and do not pass through it.
Attribution (`cfc-deq-brain: plan=… deq=… uncertainty=… style=…
protected=… candidates=…`) rides in API metadata / tool
`brain_attribution` / `CascadeAnswer.brain`; a source-audit test
asserts every surface still calls `finalize_answer`.

Finalize runs CfC over query+answer and a DEQ fixed-point solve
(budget by answer complexity), Titans/ESN ensemble uncertainty,
discourse planning (answer-first/explain/steps/compare/empathize/
clarify/exact), style conditioning mirrored from the user's register
(formality/warmth/verbosity/technical), coreference against salient
discourse entities, and candidate self-consistency scoring (raw vs
denoised vs fluency variants). Protected spans — code fences/inline
code, URLs, citations, quotes, numbers — must survive verbatim or the
candidate is rejected; a semantic-similarity gate rejects paraphrase
drift. Exact/short/structured answers pass through unchanged in text
but still through the brain.

Gap-closing additions in the same pass: uncertainty calibration
(binned observed accuracy, ECE, persisted), memory consolidation
(teacher/negative dedupe, anchor refresh, elite cap, every 32
answers), curriculum-ordered teacher replay (difficulty = length +
token rarity), and a small hand-checked paraphrase anchor corpus.
Honest limit: this makes answers varied, register-aware and
calibrated; it does not invent content — novel long-form still
escalates.

## CPU/GPU dispatch (2026-12-18)

Brain dense ops (Titans read, ESN step/readout + RLS matvecs, CfC,
DEQ, hypernetwork head, HDC bundle/bind/dot) dispatch through
`src/gpu_pseudo.rs`: fused wgpu kernels on a physical adapter under
Auto, forced under explicit GPU, identical CPU equations under
explicit CPU / software adapter / Android / no-`gpu`-feature builds.
Selection: GUI GPU panel, `GET/POST /v1/orion-synthexis/device`, or
`device` on `POST /v1/orion-synthexis/brain`; status + VRAM estimate
ride in brain attribution and the API `compute` object. See
docs/gpu-vram.md. No physical-GPU (RTX 3070) validation yet; parity
evidence is llvmpipe software-adapter dispatch vs CPU references.
