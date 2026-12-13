# Library ops: update channel, provenance dashboard, evaluation harness

Three standalone modules (serde/serde_json/eframe only, no new
dependencies), each with a data layer, unit tests, and a standalone
egui panel function. Following the combined.rs precedent, they are
included directly by `examples/library_ops_demo.rs` while parallel
rounds edit `src/lib.rs`; wiring into the app is one line each
(`pub mod update_channel; pub mod provenance; pub mod eval_harness;`
plus panel calls) and is **deferred**, not done.

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --example library_ops_demo          # unit tests, all three modules
cargo run --release --example library_ops_demo # real library + held-out tasks
# args: [library_dir] [out_dir]  (defaults ~/workspace/seedify-library, /tmp/keim-library-ops)
```

## 1. Update channel (`src/update_channel.rs`)

Per-model **opt-in** (default off for every model; nothing
auto-updates). Manifest format `keimkern-update-v1`:

```json
{
  "format": "keimkern-update-v1",
  "model": "Fixture-1B", "version": "2",
  "url": "https://…/model.keimseed",
  "sha256": "<64 lowercase hex>", "size_bytes": 123,
  "license": "Apache-2.0",
  "delta_from": {
    "version": "1", "sha256": "<installed artifact hash>",
    "delta_url": "https://…/model.delta",
    "delta_sha256": "<64 hex>", "delta_size_bytes": 45
  },
  "notes": ""
}
```

Fail-closed rules: unknown format, malformed/uppercase hash, zero
size, empty license, plain-`http://` (loopback excepted), or a delta
not smaller than the full artifact are all rejected at parse.
`plan_update` is pure: `NotOptedIn` / `UpToDate` / `Delta` (only
when the installed SHA-256 equals `delta_from.sha256` exactly) /
`Full`.

- **Checksum verification**: self-contained streaming SHA-256
  (FIPS 180-4, published test vectors in tests; constant memory for
  multi-GB seeds).
- **Delta patch** `KEIMDLT1`: 4 KiB block matcher — copy ops for
  identical blocks anywhere in the base, same-offset XOR ops for
  mostly-unchanged blocks, literal ops otherwise. Application
  re-verifies base hash, delta hash, and target size+hash, writing
  via temp+rename; failure leaves the installed file untouched.
  Limits: block hashing is per-block SHA-256 (fixture scale; a
  rolling hash is the production upgrade) and XOR payloads are
  stored uncompressed — they xor to mostly zeros and need an entropy
  coder downstream to actually save bytes on changed blocks.
- **Resumable download**: transport-agnostic `ByteSource` trait;
  bytes land in `<dest>.part`, resume appends from the existing
  `.part` length, oversized `.part` is refused, and rename into
  place happens only after size+SHA-256 verification. A mismatch
  quarantines `.part` as `<dest>.bad` — never installed.
  **Implemented transport: `file://`** (tested with interruption +
  resume). **`https://` is not wired** — no HTTP client dependency
  was added; `open_source` returns an explicit error. An HTTPS
  range-request source implements the same trait without touching
  verification logic.
- **GUI**: `update_panel` — paste manifest, installed version/hash,
  per-model opt-in checkbox, plan display. No network IO.

## 2. Provenance / license dashboard (`src/provenance.rs`)

Reads `manifest.jsonl` (required) plus `enumeration.json` and
`prune-recommendation.json` when present in the library dir; missing
optional files degrade to absent sections. The manifest records one
row per seedify *attempt*, so the dashboard keeps the **last row per
model name** and counts superseded rows. Per model: source
repo/file, license, heretic status (as recorded, never inferred),
bpw, seed bytes, cosine/MSE, enumeration verdict, keep/prune.
Summary: counts by status/license, heretic yes/unknown, total seed
bytes, seed-byte-weighted cosine, enumeration/prune totals.

Flags surface questions, they do not adjudicate: missing/`(verify)`
license, gated terms, revenue caps (LFM $10M — disclose on flagship
cards), Gemma Terms, unknown heretic status, failed seedify.
Exports markdown + JSON (`export_markdown` / `export_json`); the
report states it does not clear any license. GUI:
`provenance_panel` — load, browse grid, export.

## 3. Evaluation harness (`src/eval_harness.rs`)

One-click `run_eval` over the exact registry/budget the selector
uses, producing JSON + markdown (`write_report`), exposed in GUI via
`eval_panel` (caller supplies registry, tasks, predictor).

- **Budget accounting** per (budget, active-cap) point — default
  0.5/1/2/4/8 GB × 1–2B cap (Stanley's active cap): backbone,
  layers, working-set seed bytes vs budget, active params vs cap;
  invariant violations reported in-row, never hidden.
- **Estimated tok/s** per tier (CPU+NVMe / RTX 3070-class / phone)
  × method (seeded-resident/streamed, Direct-IO Q4/Q8) via
  `combined::estimate_speed`. These are **tier-model estimates,
  labeled NOT measured** in every report.
- **Measured**: selector µs/call, predictor tasks/s.
- **Held-out scoring** per family from `eval/` tasks: exact-match
  (tool_call compared as parsed JSON), mean NLL/perplexity only when
  the predictor supplies NLL. `code_patch` is counted **unscored**
  here — it needs execution (`eval/run_patch_harness.py`);
  string-matching a patch would be a fake metric. Procedural tasks
  measure the procedural families, not general ability (eval/README).
- Predictor is a callback with an honest label; the demo runs an
  empty baseline (0.000) and an oracle sanity predictor (1.000 on
  scored families) to prove the scoring path. **No real model
  predictor is wired yet** — that is the deferred integration, along
  with lib.rs/app panel registration.

## Deferred wiring (explicit)

1. `src/lib.rs`: three `pub mod` lines + panel calls in the app UI.
2. HTTPS range-request `ByteSource` for the update channel.
3. Real model predictor for the eval harness (core/seeded runtime).
4. Rolling-hash delta matcher + entropy-coded XOR payloads at scale.
