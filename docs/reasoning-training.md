# Reasoning-core training at scale

Frontier-gap item 1 (Stanley approved 2026-12-25). Code:
`src/reasoning_training.rs` plus the training methods in
`src/reasoning_core.rs` (`train_latent_map`, `latent_map`,
`readout_apply`, `bridge_proj_apply`, `trainable_residual_norm`,
`LatentTrainReport`). No safety filters. No new dependencies.

## Why the old held-out gain was tiny, and what changed

Old loop: held-out MSE **0.017275 → 0.017274**. Two root causes:

1. Plain SGD into the readout residual `U`, whose gradients scale
   with the ~0.005-magnitude `V` initialization — effective steps
   were ~1e-3 scale, so almost nothing moved.
2. Targets were pure hash n-gram embeddings of the answer text,
   near-unpredictable from the prompt hash embedding; rank-2
   residuals cannot memorize a hash→hash map that generalizes.

Fixes:

- **Adam + cosine LR decay + gradient clipping**, training readout
  **and** bridge_proj residuals jointly through
  `latent_map(x) = readout(tanh(x + bridge_proj(x)))`. Adam's
  per-parameter normalization makes step size independent of the
  tiny gradient scale. `train_curriculum` keeps its signature and
  delegates here (`steps` = epochs, LR capped at 0.02).
- **Verified-answer value embedding** as the main target component:
  a documented deterministic multi-frequency sin encoding of the
  verified numeric answer (+ tanh/log magnitude + category basis),
  blended with a smaller (0.35) answer-text embedding. Inputs blend
  the prompt embedding (0.55) with a structured feature embedding
  (0.9) of prompt-visible quantities — operands, register state, op
  codes, wall positions — never the answer. Honest cap: the
  answer-text hash component is mostly unpredictable noise, so MSE
  will not go to zero; that floor is real, not hidden.
- **Auxiliary multi-objective adapter head** (most trainable
  capacity lives here; core residuals are rank 2–4 by design):
  residual MLP latent regression + JEPA next-latent proxy head +
  value head + verification head (positive vs rotated-target
  negatives, stop-grad into the trunk) + halting head. Losses are
  reported separately: `latent + 0.10·jepa + 0.10·value +
  0.05·verify-BCE + 0.05·halt`.

## Curriculum

Six categories, balanced round-robin, deterministic seeded RNG
(own xorshift64*, no new deps). Every example is verified by an
independent route before `verified` is set:

| Category | Generators | Verification |
|---|---|---|
| math-algebra | `(a op b) op c`, solve `a·x+b=c`, percent, gcd, `a²+b²` | recompute / plug-back / divisibility+maximality |
| logic-state | register ops (add/sub/×2/xor), boolean formula over comparisons, adjacent-increase count | re-simulation / truth table / recount |
| planning-search | 6×6 grid shortest path, min coin change | BFS from both ends agree / DP reconstruction |
| code-ast | expression simplify (const-fold, identities, distribute), evaluate at x | eval original == eval transformed at several x |
| multi-hop | value-propagation chain, ancestor chain | sum-of-deltas / table walk |
| proof-steps | implication chain (modus ponens count), inequality transitivity, `(a+b)²` expansion | connectivity walk / sorted check / both sides equal |

Held-out split is disjoint by seed (independent RNG stream,
`seed ^ 0x9e3779b97f4a7c15`), never a slice of the training stream.
Measured coincidental prompt overlap: 4/300 (1.3%, small-space
sub-generators); the test asserts ≤2%.

## Measured numbers (this environment, CPU)

Tiny config (d=64), train 448 / held-out 192, core-epochs 14,
adapter epochs 20:

```
held-out MSE initial=0.025995 after-core-residuals=0.012500 final(with adapter)=0.006002 (76.9% total reduction)
before: losses latent=0.012871 jepa-proxy=0.016104 value=0.681139 verify-bce=0.6915 halt=0.016374 total=0.117988
after:  losses latent=0.006002 jepa-proxy=0.005510 value=0.102339 verify-bce=0.6158 halt=0.003551 total=0.047754
per-category held-out MSE: math 0.027859->0.009201, logic 0.025474->0.002885,
  planning 0.020255->0.001577, code-ast 0.026669->0.007076,
  multi-hop 0.029400->0.008244, proof 0.026313->0.007031
adapter params=18949 resident=75796B training-state(params+Adam m+v)=227388B
dataset latents=327680B
```

Full config (d=768, ~104M params), bounded run train 384 /
held-out 96, core-epochs 2, adapter epochs 3 (`#[ignore]` test
`full_config_bounded_run`, ~2 min in this environment):

```
held-out MSE initial=0.002390 after-core-residuals=0.001182 final(with adapter)=0.000898 (62.5% total reduction)
adapter params=592389 training-state=7108668B dataset-latents=2949120B
```

(MSE scale differs by dim: zero-predictor MSE ≈ 1/dim.)

These are latent-regression gains on synthetic verified tasks —
evidence the training machinery learns and generalizes to unseen
instances of these task families. They are **not** benchmark
scores and not a frontier-parity claim.

## Teacher distillation terms guard

`DatasetSource { name, license_terms, permits_training, origin }`
in a `SourceRegistry`. Rules, fail-closed:

- Self-generated verified data (`self-generated-verified`) is
  pre-registered and allowed by default.
- Any other source (escalation traces, teacher distillation,
  external dataset) must be **recorded with its license/terms
  basis** before ingestion, and ingestion is **refused** unless
  `permits_training` is true. Recording a source whose terms
  prohibit training on outputs (many provider ToS do) and then
  trying to ingest it is refused with the terms quoted.
- Unverified traces are refused even from permitting sources.
- `TrainingConfig.datasets` records source + terms + permits +
  origin + count per dataset; `manifest_hash` (FNV-1a over the
  canonical records) changes if terms/count change, and checkpoint
  resume can require an exact manifest match.
- Training itself re-checks every example's source against the
  registry and refuses unverified examples.

Trace format: JSONL, one object per line:

```json
{"source":"tier2-verified","prompt":"what is 6*7","answer":"42","value":42,"category":"math-algebra","verified":true,"features":[6,7]}
```

`features`/`steps` optional. Whole batch refused if any line is
malformed, unverified, unrecorded, or non-permitting.

## Checkpoint / resume

`TrainingCheckpoint` = core weights (`KEIMRC1` via
`core.to_bytes()`) + adapter (`KEIMAD1`) + sidecar (optimizer
step, epoch, dataset manifest hash), CRC-32 trailer, fail-closed
on magic/CRC/shape/manifest mismatch. Full-config checkpoint is
~105–115 MB (mostly the stored i8 core codes); tiny is ~0.3 MB.

## Running it — Stanley's PC (9th-gen i9, 16GB RAM, RTX 3070 8GB)

**Honest GPU note:** this training path is CPU f32. The RTX 3070
is not used by it yet (the existing `gguf-cuda` feature is GGUF
inference, a different path), and no GPU was available in the
environment where this was built, so no GPU claim is made. VRAM
use is zero; RAM at full config is a few hundred MB (core codes
~104 MB + adapter/Adam ~7 MB + dataset latents; even
train 8192 / held 1024 latents are ~57 MB) — comfortably inside
16GB. The CPU fallback is the only path, and it is the measured
one above. A GPU port would batch the adapter/core matvecs; sizes
already fit 8GB VRAM many times over, but that port is future
work, not done here.

### Windows (Command Prompt, not PowerShell)

```bat
cd path\to\synthexis-keimkern-studio
scripts\train-reasoning-core.bat
```

That builds release, runs the tiny measured-gain test, then the
full-config bounded run. Expected: `held-out MSE initial=...
final(with adapter)=...` lines like the measured numbers above
(exact values deterministic per seed; elapsed varies).

### Linux

```sh
cd path/to/synthexis-keimkern-studio
./scripts/train-reasoning-core.sh
```

### Larger runs / checkpoints / traces (CLI surface)

`run_training_cli(args) -> Result<String, String>` is the entry
point for the parent to wire into the binary (suggested arm:
`train-reasoning`). Once wired:

```bat
keimkern-studio train-reasoning --full --train 8192 --held 1024 --epochs 40 --core-epochs 25 --checkpoint reasoning-ckpt.bin
keimkern-studio train-reasoning --resume reasoning-ckpt.bin --epochs 20 --checkpoint reasoning-ckpt2.bin
keimkern-studio train-reasoning --tiny --traces traces.jsonl --register-source "tier2-verified;own escalation traces, terms permit training on outputs (recorded DATE);true;escalation-trace"
keimkern-studio train-reasoning --help
```

Flags: `--tiny|--full --train N --held N --epochs N
--core-epochs N --batch N --hidden N --lr F --core-lr F --seed N
--traces PATH --register-source "name;terms;true|false;origin"
--checkpoint PATH --resume PATH --expect-manifest HASH`.
Origins: `self-generated`, `escalation-trace`,
`teacher-distillation`, `external-dataset`.

Sizing guidance for 16GB: `--full --train 8192 --held 1024
--epochs 40 --core-epochs 25` is the default-scale run; dataset
latents ~57 MB, adapter training state ~7 MB. Time scales roughly
linearly with train×(core-epochs+epochs) at d=768; the bounded
384-example run took ~2 min here, so budget accordingly and use
checkpoints to resume rather than one giant run.

GUI: `training_panel_lines(cfg, registry, report)` returns panel
lines (config, objectives, per-source terms, last report) for the
parent to render.

## Tests

```
cargo test --lib reasoning_training reasoning_core
cargo test --release --lib reasoning_training::tests::full_config_bounded_run -- --ignored --nocapture
```

9 training tests (generators verified/deterministic, disjoint
split, terms guard four cases + unverified/malformed refusal,
manifest hashing, measured held-out gain, refusal paths,
checkpoint round-trip/corruption/manifest, CLI incl.
checkpoint+resume, panel lines) + 1 ignored full-config run.
