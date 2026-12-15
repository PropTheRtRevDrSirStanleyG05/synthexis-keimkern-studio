# Demo — Orion-Synthexis API + seeded experts (release-smart round)

Stanley (2026-12-12): shippable demo with the already-seeded models +
pseudo-AI. One command runs the whole path end to end and measures it:

```
cd ~/workspace/research/synthexis-keimkern-studio
python3 scripts/demo.py
```

That builds the release binary if needed, starts the API on
`127.0.0.1:8877` with `--library ~/workspace/seedify-library`, then
exercises, in order: `/health`, a pseudo-AI symbolic query, a chat
request answered pseudo-first (zero expert wakes), a conversational
dialogue turn, the seeded-expert library listing, single-best expert
selection (default + by query), KeimKern-core generation (the
escalation tier, `expert_wakes: 1`), and the tier counters — printing
latency per step and server RSS, then shutting the server down.
Exit code is non-zero if any step fails. Options:
`--no-build`, `--library DIR`, `--checkpoint PATH`, `--port N`,
`--keep-running` (leave the API up for your own curl/OpenAI client).

## Manual path (exact commands)

```
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --bin seedcore-lab
./target/release/seedcore-lab --serve 127.0.0.1:8765 \
    --checkpoint keimkern-scaled.ckpt \
    --library ~/workspace/seedify-library
```

`--library` may be omitted when `KEIMKERN_LIBRARY_DIR` is set or the
library sits at `./seedify-library`, `../seedify-library`, or
`~/workspace/seedify-library`. Then:

```
curl -s localhost:8765/health
curl -s localhost:8765/v1/orion-synthexis/experts | head -c 2000
curl -s -X POST localhost:8765/v1/orion-synthexis/experts/select \
  -H 'Content-Type: application/json' -d '{"query":"spark"}'
curl -s -X POST localhost:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"orion-synthexis","messages":[{"role":"user","content":"15% of 200"}]}'
curl -s -X POST localhost:8765/v1/orion-synthexis/dialogue \
  -H 'Content-Type: application/json' \
  -d '{"message":"hello, my name is Stanley","session_id":"demo"}'
```

GUI path: `./target/release/seedcore-lab` (no arguments) opens
Synthexis KeimKern Studio; the **Local API** section's *Start API*
button serves the same API (checkpoint field above it, default
`keimkern-scaled.ckpt`, bind default `127.0.0.1:8765`, unauthenticated) and the library
auto-resolves the same way, so `/v1/orion-synthexis/experts` works
from a GUI-started server too. GUI was not exercised headlessly in
this round (no display in the build VM); the API path it starts is
the one measured below. The default bind stays loopback-only; to share it on a
network, set a strong bearer token and choose a non-loopback bind; see
[the API guide](orion-synthexis-api.md#local-api-binding-and-auth).

## Seeded experts: what listing/selection does

`GET /v1/orion-synthexis/experts` scans the library directory
**header-only** (`.keimseed` tensor tables; `.keimnsd` magic +
tensor count via seek past metadata) — listing ~20 GB of seeded
models loads no weights and costs kilobytes. Each entry carries
id/file/bytes/GiB, kind, tensor count, layers, hidden size, weight
count and approx bpw (keimseed), `mlp_only`,
`conductor_compatible`, `runnable_via`, and an exact `run_command`.
Corrupt files are listed with an `error` field, never fatal.

`POST /v1/orion-synthexis/experts/select` implements single-best
selection (blend only when needed): explicit `expert_id` wins, else
keyword match on the id, else the largest conductor-compatible
MLP-only expert within optional `max_bytes`. Returns the selection,
reason, top alternates, and the run command. Selection loads no
weights (`expert_wakes: 0`).

## Conductor host status (seeded generation)

Seeded flagship experts do **not** generate inside the API process
yet — in-API escalation is KeimKern core (`keimkern-core`). The
seeded experts run through the conductor host / native export, and
each expert's `run_command` is that exact invocation:

- MLP-only `.keimseed` (Mellum2.1-12B-mlp 3.9 GB, Spark-X2.6-4B-mlp
  1.0 GB) and other conductor-layout seeds:
  `cargo run --release --example conductor_host -- gen --expert <path> --mix 2 --alpha 0.1 --max-new 8`
  (SmolLM2-135M host backbone resident, expert MLP streamed in
  bounded chunks; measured previously at ~0.56 GB peak RSS for both
  flagships, ~0.01 tok/s under shared load — docs/conductor-host.md.
  Untrained identity adapters: coherent, worse than host alone;
  mixed-vs-single PPL still loses at measured tokens. That is the
  honest state, not a demo-quality generator yet.)
- BitNet `.keimnsd`: native runner via `examples/native_export`
  `run-bitnet`. Bonsai/Maple `.keimnsd`: exact/stock GGUF export is
  the runnable path; no native runner is claimed
  (docs/native-runners.md).

## Measured (this round)

Three `python3 scripts/demo.py --no-build` runs against the
real library (23 seeded experts, 20.95 GB on disk: Mellum MLP,
Spark MLP, Bonsai 27B/9B native, Maple native, BitNet, LFM3-1.7B,
16 small seeds), 4-core VM under parallel-agent load. Release build
itself: 26m43s wall under that load (cold `target/release`).

| Step | Latency | Result |
|---|---:|---|
| startup (checkpoint + header scan of 20.95 GB library) + `/health` | ~1.17 s | experts=23, pseudo resident 43,004 B, RSS 8.4 MB |
| pseudo symbolic `sqrt(144)+2^3` | 1.2 ms | `20`, tier pseudo-ai, wakes 0 |
| chat cascade `15% of 200` | ~610 ms | `30`, pseudo-first, wakes 0 (most of the time is absorbing the turn into the unified Chimera session state, not the pseudo answer) |
| conversational dialogue | ~2 ms | name-capture slot fill, confidence 0.97 |
| experts list (23 entries) | ~1-1.5 ms | 0 header errors; Mellum 28L/hidden 2304 mlp_only, Spark 36L/2560 mlp_only |
| experts select (default / query `spark`) | <1 ms | Mellum2.1-12B-mlp / Spark-X2.6-4B-mlp, wakes 0 |
| generation, cascade off, 16 tokens | 464-800 ms | tier keimkern-core, wakes 1; reply is small-checkpoint quality (`if a > b { a } else { b }` for the France prompt — path proof, not intelligence) |
| server RSS after all steps | — | **9.5-9.8 MiB total** while listing/selecting 20.95 GB of seeded experts |
| demo result | ~3 s wall | **8/8 steps ok**, all three runs |

Unit test `api_experts_scan_and_single_best_selection` (temp library:
valid MLP seed + native header + corrupt seed + ignored file;
default/explicit/keyword/budget/unknown selection) compiles under
`cargo check --release --tests`; its `cargo test` run was interrupted
by a VM restart before a result was recorded, so no pass is claimed
for it here — the live-library demo above is the measured evidence.


## Honest limits

- Generation quality: KeimKern core is the small scaled checkpoint;
  conductor mixing is untrained-adapter and PPL-negative so far.
  The demo proves the *path* (pseudo → conversational → selection →
  generation, attributed, low RAM), not flagship intelligence.
- Expert selection is metadata/policy only; waking a selected expert
  inside the API process is the integration step that remains.
- Library scan is top-level only (no recursion into `sources/` or
  `teachers/`).
