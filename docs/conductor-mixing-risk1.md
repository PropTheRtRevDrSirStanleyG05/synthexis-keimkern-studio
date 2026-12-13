# Risk 1: conductor mixing at flagship scale — decisive test

Stanley (2026-12-12): close in on conductor mixing flagship scale
using landed seeded experts + TTT bridge safeguards + trained
adapters + JEPA gating. Mixed vs single-best at equal active
bytes, held-out PPL, adaptation tokens needed.

## Landed flagship experts: what can actually run today

| Expert | Form | Cosine | Runnable host? |
|---|---|---:|---|
| Mellum2.1-12B-A2.5B-Thinking abliterated | MLP-only seed, 4.16 GB, 28 layers, hidden 2304, MoE experts | 0.9168 | No — MLP-only, no attention/embed/head, no conductor host yet |
| Spark-X2.6-4B abliterated | MLP-only seed, 1.06 GB, 36 layers, hidden 2560 | 0.9155 | No — same |
| Ternary Bonsai 2.5 27B heretic | native ternary seeded, 5.71 GB, bit-exact | exact | No runner (qwen35 + Hadamard + GDN) |
| Maple-Preview 20B-A1B | native ternary seeded, 4.83 GB, bit-exact | exact | No runner (MoE/SWA) |
| SenseNova-Loop-9B heretic | MLP-only seedifying (tmp only at test time) | — | Not landed |

So a literal flagship-scale mixed-vs-single PPL test is **blocked
on a runnable host/conductor**, not on expert bytes: MLP-only
experts cannot generate alone, and native experts have no runner.
Any claim otherwise would be fabricated. The decisive mechanism
test therefore runs on the usable pair (host SmolLM2-135M 6bpw,
expert SmolLM-135M 3bpw seed — archive-tier confound retained and
labelled), with the full stack that flagship mixing will use:
safeguarded TTT bridge (replay + anchor + surprise-gated LR +
learned gate), JEPA per-layer energy gating, adaptation-token
scaling snapshots, routed equal-active arm.

Bridge state at flagship scale (rank 32, fp16, U+V+anchor):
Mellum 16.5 MB, Spark 23.6 MB — negligible vs 375–750 MB seed
bytes for 1–2B active at 3bpw. State bytes do not bind; adapter
quality and expert fidelity bind.

## Results (mechanism test, seq 32, held-out prose/code)

Safeguarded TTT bridge (replay ring 16, anchor decay, surprise-
gated LR, learned gate), adaptation on repo corpus, snapshots:

| Adaptation tokens | Adapt rel. delta loss | Fused α=0.1 prose PPL | Code PPL |
|---:|---:|---:|---:|
| 0 (identity) | 1.991 | 45.98 | 12.12 |
| 192 | 1.930 | 42.20 | 11.26 |
| 384 | 1.751 | 34.69 | 8.05 |
| 768 | 1.341 | (eval timed out under host load) | — |
| **A alone (single best)** | — | **13.90** | **3.71** |

Layer JEPA energy at 768 tokens: min 0.014 / median 1.558 /
max 1.916 — a few layers align almost perfectly, most remain
near-orthogonal. Per-layer gating therefore has real signal:
mix only low-energy layers, gate the rest to ~0.

Equal-active-bytes note: fused α arms activate both MLPs (2×
active MLP bytes vs A alone) and still lose by ~2.5× PPL at
384 tokens. Routed-alternate (equal active) was not reached
before the run's 1500 s timeout under parallel load (load
11–28, /tmp tmpfs filled mid-run); prior routed identity was
catastrophic (1.8×10¹⁰), so equal-active mixing is not close.

Adaptation scaling: prose log-PPL falls ~0.19 per token
doubling (192→384). Optimistic log-linear extrapolation to
A-alone PPL needs ~5 more doublings ≈ **12k adaptation
tokens**, and that ignores the asymptote: expert B is
archive-tier (3bpw, standalone PPL ~10⁷), so bridged delta
imitation caps below host quality regardless of tokens.
Delta-loss scaling (1.99→1.34 by 768) is healthier than PPL
scaling — alignment is learning, expert fidelity is binding.

## Honest verdict

**Risk 1 is not closed; it is precisely bounded.**

1. Flagship-scale mixed-vs-single cannot be measured today:
   landed flagship experts are MLP-only (no host) or native
   (no runner). SenseNova still seedifying; Ornith downloading.
2. Mechanism test with full stack (TTT safeguards + JEPA
   energy + adaptation scaling) still loses to single-best by
   ~2.5× PPL at 384 tokens, 2× active bytes. TTT/JEPA improve
   the bridge monotonically with tokens; they do not overcome
   an archive-tier expert.
3. Remaining gap, in order: (a) runnable conductor host or
   native runners (qwen35/Hadamard, Maple MoE/SWA) so flagship
   experts can generate; (b) generation-usable expert fidelity
   at flagship scale (risk 2 — 3bpw cosine 0.916 Mellum/Spark
   is the same archive band as the failing 135M expert);
   (c) LM-loss end-to-end adapter training (delta imitation
   caps diversity), per-layer JEPA gating to mix only aligned
   layers; (d) ~10⁴+ adaptation tokens or offline equivalent.
4. What is proven: bridge state is negligible at flagship
   scale (16–24 MB), adaptation is stable with safeguards
   (no divergence/forgetting blowup), layer-energy gating
   signal is real, whole-backbone routing remains the
   shippable combined-intelligence mode until (a)–(c) land.
