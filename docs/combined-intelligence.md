# Combined Intelligence — design + prototype

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley's vision (2026-12-12): combine every seeded model into one
combined intelligence that automatically picks the best layers to run
in 8 GB VRAM (or whatever is available — less for some people), with
no offloading to system RAM and no gigabytes of model resident to work.
Multi-agent/agentic use is a key motivation.

## Architecture

```
seed layer library (disk, .keimseed per model)
        │  registry: per-layer metadata (family, dims, seed bytes, roles)
        ▼
conductor = KeimKern procedural core + Chimera state
        │  role latent / alpha-hypernetwork mixture per agent
        │  budget-aware selector (VRAM budget parameter)
        ▼
active layer set ── seeds stream NVMe→VRAM tiles ──► regenerate
weights in-kernel, tile discarded, next layer. Working set =
active seeds + adapters + Chimera state + activations only.
```

- **No system-RAM offloading:** weights never sit in RAM. Seeds live
  on disk; the selected layers' seed tiles stream into VRAM and
  regenerate there. System RAM holds the conductor state (KBs–MBs).
- **No gigabytes resident:** a 9B flagship seedified at 3 bpw is
  ~3.4 GB on disk; its *active* working set is embed/head seeds +
  selected layer seeds + state. With tile regeneration only one
  layer's seeds need be VRAM-resident at a time (peak-tile accounting
  in the prototype), so even a 512 MB or 128 MB budget can run a
  deep stack slowly rather than not at all. Latency trades against
  budget: fewer resident layers = more seed streaming per token.
- **Budget parameter:** selector takes `budget_bytes` (8 GB default,
  scales to 2 GB / 512 MB / 128 MB). Below embed+head+conductor+1
  layer it fails closed (no selection) rather than pretending.

## The hard problem, honestly: layer stitching compatibility

Layers from different models do not compose for free:

1. **Hidden dims differ** (576 SmolLM, 640/1024/2048+ elsewhere).
   Fixable with projection adapters, at parameter/latency cost.
2. **Residual-stream basis mismatch** — the deep problem. Even at
   equal dims, each family's residual stream is a different learned
   coordinate system; layer N of model A expects activations in A's
   basis with A's norm statistics. The prototype's stitching spike
   measures cross-model output cosine (see Measured) — expect low.
3. **Vocab/tokenizer mismatch:** embed/head are family-specific and
   often the largest seed cost (vocab × hidden). A combined stack
   needs ONE backbone vocab; other families contribute middle layers
   only, through adapters.
4. **Norm scales / attention conventions** (RoPE bases, QK-norm,
   sliding windows, hybrid SSM layers) differ per family.

**Adapter path:** procedural alpha/U/V projections between families
(`W = Σ α_k B_k(seed) + U V^T`, tiny learned payload, seed-regenerated
like everything else). Adapters must be *trained* — ridge-regression
fit on paired hidden states is the prototype spike; production needs
distillation-style training with the conductor in the loop.
**Same-family selection works first** (shared basis, shared vocab);
cross-family is adapter-gated research, not a claim.

## Routing signal

Prototype: rule-based (role tag → cosine → size; depth-order layers).
Roadmap: learned router conditioned on conductor Chimera state +
uncertainty (entropy of core logits), per-task first, per-token
later. Chimera state is the common currency: fixed-size, family-
agnostic, carries task context across heterogeneous layer calls —
the conductor decides, layers execute, state persists.

## Multi-agent

Many agents, one library, one core. Agent = role latent
(alpha-hypernetwork mixture) + own Chimera state (~123 KB scaled
config) + own layer selection. Shared backbone/layers counted once;
marginal agent ≈ 127 KB. Conductor schedules agents/layers under a
shared VRAM budget; agents delegate to sub-agents with scoped
budgets (enforced fail-closed in prototype); harness keeps a
verified-vs-pending claims ledger per agent. Quantified in Measured:
thousands of agents fit 8 GB *accounting-wise* — compute, not
memory, becomes the limit; scheduling/throughput is the real cap.

## Prototype (src/combined.rs, examples/combined_demo.rs)

- Layer registry extracted from real seedified library headers +
  manifest (per-layer seed bytes/weights, hidden dim, roles).
- Budget-aware selector + working-set / peak-tile / f16-equivalent
  accounting at 8 GB → 64 MB.
- Stitching spike: same-family cross-model layer output cosine +
  ridge adapter fit.
- Agent registry, delegation with scoped budgets, shared-budget
  accounting, GUI panels (budget slider, selected layers, agents).
  Panel wiring into main app awaits `pub mod combined;` in lib.rs
  (deferred while parallel rounds edit it).

## Measured (2026-12-12, real library on disk)

Registry: **15 models, 362 layers, 1.48 GB seed bytes** (Falcon-H1-Tiny,
SmolLM/SmolLM2 135M+360M, SmolVLM/Docling, Granite Docling + 4.0 Nano,
LFM2/2.5 230M–450M, Gemma 3 270M). Hidden dims 512–1024; embed+head
seed cost 6.3 MB (Falcon) to 67.3 MB (Gemma 3, 262K vocab) — vocab is
the entry fee, as predicted.

Selection (working set = embed/head + conductor 1.0 MB + layer seeds):
- 8 GB / 2 GB / 512 MB: full backbone fits every role tested
  (tool→LFM2.5-350M 16/16 layers, 134.0 MB; multimodal→LFM2.5-VL-450M;
  coding/edge→Gemma 3 270M 18/18, 101.6 MB — note its manifest cosine
  1.000 is suspect and skews tie-breaking; selector quality is only
  as good as registry metadata).
- 128 MB: tool/multimodal drop to 15/16 layers, 127.2 MB.
- 64 MB: partial stacks still run — coding/edge Granite 4.0 Nano
  7/28 layers (63.0 MB), tool LFM2.5-350M 5/16 (62.2 MB).
- Peak-tile working set (one layer resident): 35.4 MB (LFM) /
  70.2 MB (Gemma, embed-dominated). Depth degrades gracefully with
  budget instead of failing — the core vision property, verified at
  accounting level.

Multi-agent (shared Gemma backbone, marginal agent 127 KB):
n=1 total 101.8 MB; n=100 → 114.3 MB; n=1000 → 228.7 MB, all inside
8 GB with ~61k more agents fitting accounting-wise. Memory is not
the agent limit; compute/scheduling is.

Stitching spike (SmolLM-135M vs SmolLM2-135M layer-0 attn_q, both
576×576, reconstructed from seeds, random fixture inputs):
- Cross-model output cosine **0.0016** — residual bases are
  effectively orthogonal even same-family/same-dim. No free stitching.
- Ridge adapter: 64-dim slice fit cosine 0.58, held-out **0.20**;
  full 576 fit 1.000, held-out **0.38**. Adapter overfits fixture
  activations; real paired-activation training is required and
  unproven. This is the research-risk core of cross-family mixing.

Tests: 5/0 standalone logic tests (registry accounting, selector
budget incl. fail-closed, adapter recovery, agent sharing/delegation
scope). Full cargo example build was contended by parallel rounds
(release lib compile >13 min under load); demo numbers above were
replicated by header parsing + keimseed export, same code paths.

## Limits / research risk

- Cross-family stitching quality unproven; adapters need training
  data + compute. Same-family depth selection is the safe subset.
- Seed streaming latency NVMe→VRAM per token at small budgets:
  unmeasured on real GPU (this host has none); bandwidth math only.
- Embed/head cost dominates small budgets for large-vocab models;
  factorized/procedural embeddings are the mitigation (core already
  does this; foreign backbones don't).
- Router quality (learned) and per-token selection: future work.
- Reconstruction cosine ~0.91–0.99 at 3 bpw bounds layer quality;
  stitching errors compound across adapters.
