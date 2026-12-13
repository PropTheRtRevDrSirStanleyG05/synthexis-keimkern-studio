# Flagship-pair adapter PPL: JEPA alignment test

Stanley (2026-12-12 15:19 PST): universal tokenizer adapters + TTT
bridge with/without JEPA alignment loss + JEPA embeddings from real
corpus, held-out PPL, adaptation tokens, bytes, adopt/reject per
surface. Script: `examples/jepa_adapter_ppl.py`. Nothing pushed.

## Pair availability (honest blocker)

Literal flagship pair cannot run today: Mellum/Spark are MLP-only
seeds with no conductor host, Bonsai/Maple native seeds have no
runner, SenseNova still seedifying (docs/conductor-mixing-risk1.md).
Scaled proof on the usable pair, same stack flagship mixing will
use: host SmolLM2-135M 6bpw (generation-usable), expert SmolLM-135M
3bpw seed export (archive tier, known confound). Dims 576/30 layers,
shared tokenizer, so the universal-tokenizer adapter is identity in
this test; its bytes (172–348 KiB/expert, docs/universal-tokenizer.md)
are accounted, not re-measured.

## Setup

Adaptation: 16 chunks × 64 tokens = 1,024 tokens alternating repo
prose/code, online 1 TTT step/chunk, lr 0.05, rank-32 bridge
`db' = db + (db@V)@U^T`, norm-matched expert delta, fusion
`(1-alpha)*da + alpha*db'`. Snapshots at 192 and 1,024 adaptation
tokens. Held-out PPL: 1 prose chunk + 1 code chunk (64 tokens each,
disjoint fixed texts; small eval, directional). Host load extreme
(load avg 5–23, shared 1.5 CPU); timings are not speed claims.

JEPA alignment (surface 3, docs/jepa-tokenizer-ttt.md): adapted
expert delta must predict future universal latent
`z = Proj(mean host residual t+1..t+4)`, Proj fixed orthonormal
576→64. Predictor 576→rank32→64 shared across layers, pretrained on
host deltas da→z from the real adaptation corpus, then frozen
(anchored; never trained on expert states). Per-row RMS
normalisation is mandatory: unnormalised predictor diverged
(held-out relative energy 13.8); normalised: **host 0.817, expert
1.124** (1.0 = predict zero). The predictor genuinely predicts host
futures and the expert delta is measurably off-manifold — the
alignment signal is real but modest.

JEPA-embedding arm: bridge basis V initialised from top-32 input
directions of the JEPA predictor (structured subspace from real
corpus activations) vs random init — scaled analog of
JEPA-pretrained universal embeddings initialising the adapter.

## Results (held-out PPL, alpha=0.1 unless noted)

| Arm | cos @192 | PPL @192 prose/code | cos @1024 | PPL @1024 prose/code | PPL @1024 alpha=0.25 |
|---|---:|---:|---:|---:|---:|
| A alone | — | — | — | **7.95 / 2.78** | — |
| Identity bridge | 0.001 | 20.34 / 6.57 | — | — | 3,139 / 3,243 |
| TTT delta-only | 0.190 | 13.08 / 3.74 | 0.196 | 13.46 / 3.56 | 831 / 136 |
| **TTT delta+align λ=0.5** | 0.187 | 13.08 / 3.73 | **0.209** | **12.62 / 3.49** | 855 / 170 |
| TTT delta+align λ=2.0 | 0.103 | 14.68 / 5.06 | 0.207 | 12.97 / **3.41** | **407 / 123** |
| TTT align-only | 0.002 | 20.08 / 6.34 | 0.004 | 20.53 / 6.45 | 4,110 / 3,296 |
| JEPA-init delta | 0.162 | 13.10 / 3.79 | 0.183 | 15.38 / 3.92 | 1,535 / 564 |
| JEPA-init delta+align λ=0.5 | 0.163 | — (run cut by VM restart) | | | |

## Verdict per surface

- **JEPA alignment loss: ADOPT (λ≈0.5).** At equal adaptation
  tokens and equal state bytes, delta+align beats delta-only on
  held-out PPL at 1,024 tokens (12.62/3.49 vs 13.46/3.56, prose
  −6%) and held-out delta cosine (0.209 vs 0.196). λ=2.0 also beats
  delta-only at 1,024 tokens and is far better at alpha=0.25
  (407/123 vs 831/136), but hurts early (192 tokens: cos 0.103,
  PPL 14.68/5.06) — alignment needs a warmup or λ ramp. No benefit
  at 192 tokens for λ=0.5 (identical PPL); the win is a
  longer-horizon regularisation effect, consistent with the
  synthetic fixture (docs/jepa-tokenizer-ttt.md surface 3) but
  smaller with a real teacher, as predicted there.
- **Align-only: REJECT.** Cosine 0.004, PPL = identity. Latent
  prediction alone does not translate dialects; it only regularises
  delta imitation. (Synthetic align-only win did not transfer —
  fixture teacher was noisy, real delta teacher is clean.)
- **JEPA-structured basis init: REJECT at this scale.** Worse than
  random init at every snapshot (cos 0.162/0.183 vs 0.190/0.196;
  PPL @1024 15.38/3.92 vs 13.46/3.56; alpha=0.25 catastrophic
  1,535/564). Predictor input directions are host-future-predictive,
  not expert-delta-expressive; constraining the bridge basis to them
  starves translation. JEPA-pretrained universal *embeddings* (the
  synthetic win, surface 1) are a different surface — embedding
  table structure, not bridge basis — and remain untested on real
  corpus; do not conflate. JEPA-init+align cos @192 0.163 shows
  alignment does not rescue the init early; full arm cut by VM
  restart, not claimed.
- **Mixing still loses to host alone** (best 12.62 vs 7.95 prose):
  archive-tier expert confound unchanged. Alignment improves the
  bridge; it does not make this pair smarter than its best member.
  Flagship usable experts remain the gating test.

## Bytes

Bridge state fp16 rank-32: 2,211,840 B (2.21 MB) for 30 layers.
JEPA predictor shared fp16: 40,960 B. Universal adapter:
172–348 KiB/expert (prior doc). Total JEPA overhead ≈ 41 KB shared
— negligible against bridge state and seed bytes. At flagship dim
4096, rank-32 factorised predictor 520 KiB shared
(docs/jepa-tokenizer-ttt.md); do not ship full predictor.

## Caveats

Small held-out eval (128 tokens), single seed, archive-tier expert,
shared-tokenizer pair (universal adapter untested here), adaptation
corpus = repo prose/code only, predictor target is host residual
latent (not universal-token embedding latent — that variant needs
the conductor host). Two OOM kills and one timeout under parallel
load during measurement; reported numbers are from completed runs
only. Next: flagship pair when a runnable host lands, λ ramp,
larger held-out set, universal-latent target.
