# Speculative decoding + persistent agent memory

Local-only implementation round (2026-12-12). BPE token-level, full Chimera
kept, nothing pushed. Two standalone modules (no crate deps, own RNG, same
pattern as `paradigms_*`) because parallel rounds own `lib.rs`/`api.rs`;
GUI/API exposure is via `panel_lines()` / `to_json()` / `summary_json()`
seams, wiring deferred (see end).

Files: `src/speculative.rs`, `src/agent_memory.rs`,
`examples/speculative_memory_bench.rs`, plus a one-hunk change to
`src/keimkern.rs` (`#[derive(Clone)]` on `KeimState` — snapshot/rollback).

Run: `rustc -O --edition 2021 examples/speculative_memory_bench.rs -o /tmp/spec_mem_bench && /tmp/spec_mem_bench [fixture|ckpt|memory]`
(from repo root; `ckpt` reads `keimkern.ckpt` /
`keimkern-teacher-distilled.ckpt`).
Tests: `rustc --edition 2021 --test -O src/speculative.rs` (8/8),
`rustc --edition 2021 --test -O src/agent_memory.rs` (14/14, incl. the 7
`paradigms_memory` tests it reuses).

Wall-clock tok/s below was measured on a shared 1.5-CPU box with parallel
agents running; absolute tok/s swung several-fold between runs. Acceptance
rates, step/work counts, and recall counts are deterministic and are the
numbers to trust; wall speedups are reported with that caveat.

## 1. Speculative decoding (`src/speculative.rs`)

Draft proposes `gamma` tokens; target verifies. Sampling mode is the
Leviathan/Chen accept-reject scheme (accept `x~q` w.p. `min(1, p(x)/q(x))`,
resample rejections from `norm(max(0, p-q))`, bonus token on full accept),
so output distribution is **exactly** the target's (same temperature/top-k
applied to both — exactness is w.r.t. the truncated target). Greedy mode
accepts iff draft token = target argmax; output is token-for-token the
target's greedy output. Both properties are unit-tested (greedy exactness
across seeds/gammas; sampling TV distance < 0.02 vs target p over 40k
trials, incl. top-k; measured acceptance vs analytic `sum min(p,q)`).

Seams: `SeqModel` trait (`step`, `verify_batch`, `rewind`, `State: Clone`).
`verify_batch` defaults to a sequential loop; a batched expert/teacher
overrides it with one parallel forward. `rewind` defaults to
snapshot+replay (recurrent state cannot un-consume rejected tokens); a
KV-cache target overrides with O(1) truncation. Adaptive gamma (+1 on full
accept, halve on <half accept) included.

### The recurrent-target problem (main honest limit)

Speculative decoding pays when verify is batched: round cost ≈
`gamma·draft + 1·target`. A Chimera target verifying sequentially pays
`gamma·draft + gamma·target + bonus-step + replay`, which is >1× the AR
cost at **any** acceptance rate (`modelled_speedup` encodes this; even
alpha=1, c=0.1, gamma=4 gives <1). So KeimKern-draft → KeimKern-target can
never speed up; the win requires draft=small KeimKern core →
target=batched seeded expert / teacher, which does not exist in-tree yet.
The batched arm below is therefore a **simulated** cost model (busy-work
steps, verify work done once), labeled as such.

### Fixture results (Markov draft/target, vocab 64, draft:target cost 1:10)

| verify | gamma | acceptance | work speedup* | modelled (iid-alpha) |
|---|---|---|---|---|
| batched (sim) | 2 | 0.768 | 1.26× | 1.97× |
| batched (sim) | 4 | 0.640 | 1.77× | 1.77× |
| batched (sim) | 8 | 0.527 | 2.24× | 1.17× |
| sequential | 2 | 0.768 | 0.75× | 0.74× |
| sequential | 4 | 0.640 | 0.58× | 0.46× |
| sequential | 8 | 0.527 | 0.43× | 0.22× |

\* Deterministic work-unit accounting from step counts (draft step = 0.1
target units). Modelled vs measured diverge because per-position
acceptance is not iid (early positions accept more) and replay/bonus
steps are in the work count but not the simple model. Adaptive gamma
(batched) settled at gamma=4, acceptance 0.642.

### Real checkpoints: acceptance 0.000 — pair is unusable as draft/target

Draft `keimkern.ckpt` → target `keimkern-teacher-distilled.ckpt` (both
vocab 1024, hidden 128, equal step cost; `keimkern-scaled.ckpt` is vocab
2048 and cannot pair with either). Prompt "The capital of France is",
64 tokens:

- Greedy gamma=2: acceptance **0/127**; gamma=4: **0/250**. Temp 0.8: also
  0. Greedy output still exactly equals target-only AR (correctness holds
  at zero acceptance — every token is a correction).
- Teacher-forced diagnostic (both models on the same target-greedy
  prefix): argmax agreement **0/32**, mean p_target(draft argmax) =
  **0.0003**. The two checkpoints have sharp, mutually disjoint
  distributions (both degenerate into different repetition loops). This
  is a draft-quality failure, not an algorithm bug: self-draft
  (target→target) gives acceptance 1.000 and exact output.
- Wall speedup 0.08–0.24× (noisy box; direction is unambiguous).

Conclusion: speculative decoding here is **correct and ready, but has no
usable draft/target pair and no batched target yet**. Prerequisites for a
real win, in order: (1) a draft distilled from / co-trained with its
target (acceptance is the whole game — need alpha ≳ 0.5); (2) a batched
verify path for the seeded-expert/teacher target (one forward scoring
gamma positions + KV-truncate rewind). Until then, do not enable it for
KeimKern→KeimKern generation.

Other limits: draft q stored as full-vocab f64 per position
(gamma × vocab × 8 B transient); no tree drafting; no draft/target
vocab mapping (shared BPE required, asserted).

## 2. Persistent agent memory (`src/agent_memory.rs`)

Per-(agent, project) fixed-size associative memory over `(key, value)`
facts, two stores over the same facts:

- **HDC/VSA**: `bound = key_hv XOR value_hv` (4096-bit), superposed into
  per-dimension majority counts (i16 × 4096 = 8 KiB, fixed size).
  Query unbinds and decodes by nearest candidate value.
- **Titans** surprise-gated MLP (`paradigms_memory::TitansMemory`,
  d=24, h=48, 9,504 B of weights) over hash-projected text embeddings;
  gated writes (redundant fact re-store writes ~0), momentum, forgetting
  gate. V2 persistence stores another 9,504 B of momentum for this config.

Candidate key/value **strings** are stored verbatim for decoding (counted);
the **pairing is not stored** — association lives only in HDC counts +
Titans weights, so recall can fail/abstain. Symbol hypervectors and
embeddings are hash-regenerable (seed accounting).

Persistence: `KEIMMEM1` magic + u32 version + payload + CRC-32; atomic
save (tmp + rename); load rejects bad magic/version/checksum/truncation/
trailing bytes/insane dims (all tested). Version 2 persists Titans
momentum with the weights, surprise EMA, and counters so post-restart
online updates continue from the saved optimizer state. Version 1 remains
readable and initializes momentum cold. `MemoryStore` maps
(agent, project) → slug+hash filename (path-traversal-safe). Round-trip is
byte-identical; v1 compatibility and v2 update-trajectory tests cover the
format.

### Capacity (synthetic facts `key{i} attribute -> value{i}`, default cfg)

The historical capacity measurements below predate v2's persisted momentum;
recall measurements are unchanged, but current on-disk totals include a
second Titans-sized optimizer-state payload.

| facts | HDC recall@1 | Titans recall@1 | combined | abstain | persisted |
|---|---|---|---|---|---|
| 4 | 4/4 | 4/4 | 4/4 | 0 | 17.5 KiB |
| 8 | 8/8 | 5/8 | 8/8 | 0 | 17.6 KiB |
| 16 | 16/16 | 8/16 | 16/16 | 0 | 17.9 KiB |
| 32 | 32/32 | 5/32 | 32/32 | 0 | 18.3 KiB |
| 64 | 64/64 | 6/64 | 64/64 | 0 | 19.3 KiB |
| 128 | 123/128 | 3/128 | 123/128 | 48 | 21.2 KiB |

Persisted size is ~fixed (Titans 9,504 B + HDC counts 8,192 B + strings);
growth is only the candidate-string codebook. 6-fact example: 17,987 B
(17.6 KiB). Abstention at 128 facts is the conservative margin/score
floor firing as HDC sims shrink — ranked recall is still 123/128.

Fusion is **gated**, measured: any fixed Titans blend destroys exact-key
recall (0.5/0.5 → 11/64 combined; 0.15 weight → 47/64) because HDC sims
shrink with bundle size while Titans cosines don't. If a candidate has
real HDC signal, rank by HDC (Titans tiebreak); else rank by Titans
(paraphrase channel: "color favorite" → teal ranked first, Titans cos
0.71, HDC sim ~0). Confident `recall()` abstains on Titans-only signal:
unknown key scored Titans cos 0.604 vs 0.688–0.710 for true paraphrases —
too thin to trust. Titans capacity is genuinely weak at this size
(sequential-write interference; no rehearsal possible since pairings
aren't stored): a 57 KiB config (d=48, h=128) only reached Titans 25/64
vs HDC 64/64. Titans' role is paraphrase/generalization, not capacity.

Other limits: no delete/update semantics (re-storing a key with a new
value adds a competing binding; newer wins only as counts/weights shift);
whole-string symbol hv means HDC is exact-key only (word-order swaps get
~0 sim — a word-level bundle encoding would fix paraphrase HDC, not done);
CRC-32 is a checksum, not a MAC (no tamper resistance); embeddings are
hash projections, not learned semantics.

## Deferred wiring (parallel rounds own these files)

- `lib.rs`: `pub mod speculative; pub mod agent_memory;` (agent_memory
  includes `paradigms_memory` via `#[path]`, so it compiles standalone
  and as a crate module; if `paradigms_memory` is later wired as its own
  crate module, switch the inner include to `crate::paradigms_memory` to
  avoid a duplicate module instance).
- GUI: render `SpecStats::panel_lines(batched)` /
  `AgentMemory::panel_lines()` as label lines; API: embed
  `SpecStats::to_json()` / `AgentMemory::summary_json()`.
- `KeimAdapter` (SeqModel for KeimModel) currently lives in the bench
  example; move beside the conductor when wiring. It needs the
  `KeimState: Clone` derive (landed with this round).
- Real speculative win needs: co-trained/distilled draft + batched
  expert verify (above). Real memory use needs: conductor/agent loop
  calling `remember`/`recall` and a store directory choice.
