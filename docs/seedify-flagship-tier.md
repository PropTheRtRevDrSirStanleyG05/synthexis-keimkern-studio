# Flagship tier default: entropy-4bit + G128

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley (2026-12-12): "I thought I already set you to entropy 4-bit +
G128 weight grouping." It was measured and recommended
(docs/seedify-quality-frontier.md, docs/seedify-g128.md) but never
wired as the default. Now it is.

## Tier policy (binding)

| Tier | Who | Format | Rate |
|---|---|---|---|
| **Flagship / teacher (default)** | practical flagship list, teachers | entropy-coded 4-bit scalar, **G128** grouping, raw f32 norms/biases (<4096 numel) | nominal 4.0625 bpw, effective measured per file, ~3.24 target |
| Archive / bulk | non-flagship library | seed-basis `quality_3bpw_v2` | 3.00 bpw nominal |
| Native | binary/ternary models | seeded at native bpw (`native-seed`) | ~1 / ~1.58 bpw |

Code: `seedify_frontier::ScalarTier::flagship_entropy4_g128()`,
`Allocation::flagship()`, `LibraryTier::default_for(native, flagship)`,
container `KEIMF4G1` (`flagship_encode`/`flagship_decode`, honest
whole-file effective bpw in the report including raw tensors).

CLI: `keimseed seedify --preset flagship --input MODEL --out MODEL.keimf4g`
(alias `--preset entropy4-g128`); `keimseed info/export` understand
`.keimf4g`. GUI: Seedify panel primary button is the flagship tier;
archive seed 3bpw is the secondary button.

## Evidence

- Scalar 4-bit g64 entropy-coded on SmolLM2-135M: **3.24 effective
  bpw, PPL 28.7 vs 22.0 original, generation usable** (frontier round).
- Seed-basis 3bpw (v2 cosine 0.9405) and scalar 3-bit both generate
  garbage at 135M; seed 6bpw (cosine 0.9953) is exact but 6 bpw.
- G128 grouping: seed-basis G128 measured cosine 0.9375 / entropy
  2.640 bpw vs G16 baseline 0.9106 / 2.694 at fixed 3.0 bpw
  (docs/seedify-g128.md) — scale sharing is nearly free.
- Scalar G128 vs G64 proxy (Python, 2M weight-like samples, log-scale
  codes as in Rust): Gaussian eff. 3.351 vs 3.493 bpw, cosine
  0.99330 vs 0.99467; Laplace eff. 2.853 vs 3.077 bpw, cosine
  0.98722 vs 0.99048. G128 trades a small cosine cost for a larger
  entropy saving; whole-model PPL/generation at G128 on a flagship
  remains to be measured (bench: examples/flagship_tier_bench.rs).
  Do not quote ~3.24 as measured for G128 until that bench lands on
  a real model — 3.24 is the g64 measurement and the target.

## Top-5 pipeline coordination

The running top-5 queue (Ornith/Qwen/Gemma/Nanbeige/Granite MLP-only)
is seedifying at archive seed 3bpw v2 and is **not** interrupted or
reconfigured by this change. Those five are flagships, so per policy
they should additionally get flagship-tier copies for teaching/
generation; re-seed decision data: flagship tier is ~8% larger than
3.00 bpw archive at target effective bpw (3.24/3.00), generation-
usable where archive is not at small scale, and scalar (not seed-
basis) so conductor/regeneration paths differ. Recommendation:
finish the archive queue as-is (knowledge experts for conductor),
then flagship-tier the same five from source before deleting sources
where disk/quota allows; if sources must be deleted first, flagship
copies require re-download. SenseNova/Mellum/Spark MLP seeds already
landed are archive tier under this policy.

Note 2026-12-12 ~14:46 PST: top-5 download hit disk quota exceeded
(Ornith 20.91/37.80 GB) despite 47 GB df-available — quota, not
filesystem space, is the binding constraint on this host right now.
