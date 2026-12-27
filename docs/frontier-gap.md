# Frontier-gap round (2026-12-25)

Stanley approved adding/doing all of the frontier-gap items **before
benchmarking**. **Benchmark protocol (binding): do not benchmark before
Stanley says so. When he orders it: pre-memory run with reasoning
looping preset OFF (100M pure), post-memory run with looping preset
9B.** No 46-suite or benchmark run was performed in this round;
error-taxonomy tests use fixtures only. Update 2026-12-26: Stanley
ordered full benchmarks, then deferred updated benchmarks ("leave out
updated benchmarks for now") after pass 1 (Off) completed at
7,183/19,221 vs old 7,185/19,221, exposing bench-runner
perception/attribution gaps that were then fixed (calculator gate on
Core/Expert tiers, preset env, word-problem perception). No updated
benchmark doc was published; Dec 23 results stand and are not hidden.
Rerun only when Stanley orders it, same Off/9B protocol, new-vs-old
side by side. **Update 2026-12-26 (later): Stanley ordered the reruns;
unified pass 1 = 7,188 (37.40%), interconnection/latency rerun =
7,054 (36.70%, citation-hedge NLI collapse), hedge-fixed v0.3.17
rerun = 7,698/19,221 = 40.05% pre-memory preset OFF; pass 2 9B
dropped per his 30-second inference-speed rule. Consolidated record:
docs/benchmarks/pseudo-benchmarks.md.**

All items are local-only work; nothing was pushed, tagged, or
released. No frontier/parity claim is made anywhere below — gains are
reported as measured on held-out verified tasks/fixtures.

## 1. Reasoning-core training at scale
`src/reasoning_training.rs` + `train_latent_map` in
`src/reasoning_core.rs`; CLI `keimkern-studio train-reasoning`, scripts
`scripts/train-reasoning-core.bat` (Windows CMD) / `.sh`, full guide
[reasoning-training.md](reasoning-training.md). Six verified
curriculum families, Adam + cosine decay, terms-guarded teacher
distillation (unrecorded/non-permitting sources refused),
checkpoint/resume (KEIMRT1, CRC fail-closed). Held-out tiny-config
MSE 0.025995 → 0.006002 with adapter (76.9%); full d=768 bounded
0.002390 → 0.000898 (62.5%). GPU path does not exist yet — training
is CPU f32, RTX 3070 unused, VRAM 0; scripts say so plainly.

## 2. Benchmark error-taxonomy tooling
`src/error_taxonomy.rs`: JSONL/JSON/CSV parsing, deterministic
failure classification (parse/missing-knowledge/reasoning/
arithmetic/format/retrieval/code/timeout) with auditable rule
strings, per-suite/category/mechanism reports, run comparison,
next-mechanism recommendations ranked by failure mass. Fixture
tests only.

## 3. Knowledge coverage
`src/knowledge_coverage.rs`: text/markdown/HTML importers, chunking
with provenance + temporal metadata, coverage-gap reports, delta
updates with stable chunk ids, hard RAM caps with counted eviction,
BM25 search. Fixture recall@3 0.00 → 1.00 after ingestion.
Wired into `CentralExecutive` (evidence accounting in bottleneck).

## 4. Long-document hierarchical memory
`src/longdoc_memory.rs`: section segmentation with exact offsets,
outline/extractive-summary hierarchy, cross-section cited evidence,
hard byte cap with LRU/least-trust eviction, KEIMDOC1 CRC sidecar,
ChimeraState bus summary traces. 61-section fixture QA incl.
distant-section and cross-section joins. Wired into
`CentralExecutive`.

## 5. Repo-level coding agent loop
`src/repo_agent.rs`: multi-file candidates applied only in a sandbox
copy, test command under ToolSandbox (timeout kill, cleared env,
bwrap no-network when available, fail-closed by default),
error-driven bounded repair, unified diff, `applicable_edits()` only
when tests pass, verified traces to skill library/bus. Real repo is
never written.

## 6. Multimodal tiny encoders
`src/multimodal_tiny.rs`: document layout blocks, bar-chart pixel
extraction, ruled-table extraction with exact-rational numerics +
calculator-verified column sums, tiny image encoder (589,864 B at
d=768). Classical CV heuristics — borderless tables, line/pie
charts, photos, handwriting out of scope. No audio output.

## 7. Latency engineering
`src/latency.rs`: preset latency harness (bounded repeats, cannot
become a benchmark run), packed-ternary LRU tile cache
(bit-identical), fused norm+matvec+tanh (no reliable speedup
claimed: measured 0.99–1.07× under load), wgpu dispatch via
existing `gpu::try_dense_forward_cached` with scalar CPU fallback
(no AVX assumption). wgpu exercised on llvmpipe software adapter;
physical GPU/RTX 3070 execution unvalidated.

## 8. Weight-Space Editor/Maximizer + Chimera memory branches
`src/weight_editor.rs`: KEIMRC1/2 tensor editing — per-role/layer/
expert/branch scaling, low-rank deltas, SuLoRA router tilt, ternary
tuning, pruning, task-vector arithmetic, activation-guided
importance; diagonal CMA-style search + analytic/finite-difference
polish on held-out verified + memory tasks (associative/delayed
recall, forgetting balance, multi-hop, contradiction/update,
ChimeraState trace fidelity); snapshot + consolidation gate with
byte-exact rollback; proof-traced edits; KEIMWD2 delta export/import.
Every Chimera branch editable incl. ROSA codebook and 15 per-block
scalars (LIV decay, TTT eta, Titans gates, …), KEIMRC2 storage,
KEIMRC1 loads. Per-branch sessions (dim32 fixture): 7/9 committed,
ttt_e2e and jepa rolled back byte-exact; full-session held-out
memory loss 0.048282 → 0.036992 from edits alone. Main-stack
Titans/RMA/JEPA adapters included; main-stack
State/LIV/TTT/SuLoRA/ROSA/Gated-DeltaNet weights have no flat
accessor yet (precise remainder). Optimizes existing weights;
creates no frontier knowledge.
