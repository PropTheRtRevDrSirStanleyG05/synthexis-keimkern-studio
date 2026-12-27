# Synthexis KeimKern Studio v0.3.16

Latency bottleneck fix + KeimKern⇄StanPress interconnection parity.
Validation-only; not production-ready. No full benchmark was run for
this release.

## Corpus startup latency (root cause)

The corpus was already a process-wide `OnceLock` BM25 inverted index
and FRESH reset never reloaded it — the cost was per-process startup:
parsing + indexing the 149 MB Simple Wikipedia TSV took ~6.5 s of CPU
in every runner. With 8 runners on a 1.5-CPU host each load took
32–42 s wall, blowing the 20 s first-case timeout; the harness killed
and restarted each runner into the same load, so a full bench made
zero progress in 22 minutes.

- Binary sidecar cache (`<index>.kbin`): the parsed index is cached
  checksummed, keyed to the TSV's length + mtime, written atomically
  (best effort) by the first process to load; later processes
  deserialize it and share it via the OS page cache. Any mismatch or
  corruption falls back to the TSV parse — results are identical,
  only load time changes. `KEIM_CORPUS_CACHE=off` disables it,
  `KEIM_CORPUS_CACHE_PATH` overrides the location.
  Measured: load 6.74 s → 0.167 s single process; 8 concurrent loads
  42 s wall → 1.45 s; MC bonuses byte-identical.
- Batch `mc_bonuses`: question retrieval, doc weights and phrase
  haystacks computed once for all choices instead of once per choice
  (identical bonuses). Reusable thread-local score buffer and
  precomputed BM25 doc denominators in search.
- Runner ready-handshake (`KEIM_RUNNER_READY=1`): runners warm shared
  read-only state and signal readiness before accepting cases; the
  eval harness waits on it with a separate startup budget and binds
  the `.kbin` read-only, so startup load is never charged to a case
  timeout and the kill/restart/reload loop cannot recur.
  Measured: ready in 0.51 s single, ≤1.84 s at 8 concurrent runners;
  800 targeted cases at jobs=8 through the sandboxed harness in 14 s.

## Parity with StanPress (Orion-Synthexis)

Full table: `docs/interconnection-parity.md` (identical in both
repos). Documented differences only: Chimera shared across tiers here
vs fully unified in the plugin, DIM/scale, RMA absence in the plugin,
and async code-verification timing in JS. This round:
`CentralExecutive::process` now perceives calculator-first like
StanPress `Brain.process` (primary trace into the DEQ latent,
arithmetic task type); the plugin gained the finalize citation stage,
diverse calculator candidate in voting, reasoning-checkpoint penalty,
router-after-evidence, batch MC bonuses and an inverted-index BM25.

## Verification

- Targeted first-200 (fresh, reasoning Off): GSM8K 22, MATH 11,
  SVAMP 52, AQuA 54 — identical to v0.3.15, corpus bound and unbound.
- Corpus module tests including binary-cache roundtrip, corruption
  and staleness fallback, batch/single equality.
