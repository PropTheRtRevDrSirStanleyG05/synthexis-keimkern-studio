# Interconnection parity — KeimKern ⇄ StanPress (Orion-Synthexis)

Audited 2026-12-26 (latency + parity round). Both repos implement the
one unified executive; this table is the equivalence record. Mechanism
parity is the claim — not line-for-line or score parity.

## Documented differences (only these)

| Difference | KeimKern | StanPress plugin |
|---|---|---|
| Chimera placement | Chimera Memory Layers shared across Tier 1 / Tier 2 (No-Auth+BYOK) / Tier 3 (GGUF) via the `ChimeraState` bus | Fully unified including Chimera — no GGUF/API tiers, Chimera is a stage of the one executive |
| Scale / DIM | Brain DIM larger; corpus = Simple Wikipedia TSV (236,742 docs) + binary `.kbin` sidecar cache | Brain DIM = 32; corpus = site knowledge-pack chunks (no 149 MB corpus ships client-side) |
| RMA branch | Present in Chimera stack | Absent in plugin Chimera (8 branches: LIV, State Matrix, Gated DeltaNet, ROSA, SuLoRA, TTT-E2E, JEPA, Titans) |
| Code verification timing | Synchronous inside `finalize_answer`, before router/voting | Async (`finalizeAnswerAsync`) because JS verifiers are async; router final + record deferred to include the code outcome, same semantics |

## Stage equivalence

| Stage | KeimKern | StanPress | Status |
|---|---|---|---|
| Perception first | MC/format parse + calculator perception (quantity ledger, equations, LaTeX, one primary trace) before generation in cascade resolve; `CentralExecutive::process` now also perceives first (primary trace → DEQ latent, numeric task type) | MC/format parse + calculator perception before generation; `Brain.process` perceives first | Equivalent (process perception added KeimKern-side this round) |
| Ledger / calculator | Compositional quantity ledger + equation + LaTeX perception; grounding gate on every finalize; protected values | Same ledger/equation/LaTeX perception; grounding gate on every finalize; protected values | Equivalent |
| Candidate selection | Structured vs calculator candidate compete in executive selection; agreement keeps richer text, disagreement exact trace wins | Generators submit candidates competing with calculator candidate, same rule | Equivalent |
| MC voting | Independent corpus / kb-fact / kb-table / calculator / reason / latent paths vote; abstain on no signal | Same independent paths + vote semantics | Equivalent |
| Corpus MC bonus | BM25 inverted index, batch `mc_bonuses` (question retrieval once), binary-search postings, `.kbin` cache load | BM25 inverted index (site KB + `CorpusIndex`), batch `mcBonuses`, binary-search postings | Equivalent (batch + inverted index added StanPress-side this round; `.kbin` is KeimKern-only because only it loads a 149 MB TSV) |
| Citation | `citation_stage` in finalize: exact-payload check, unsupported passage sentences dropped (hybrid lexical+semantic), hedge when none supported | `citationStage` in finalize with same rules (additions hybrid verifier, lexical fallback); citation support also centered in KB selection | Equivalent (finalize stage added StanPress-side this round) |
| Code verify / repair | Verify in finalize, prompt examples as oracle, verifier-feedback repair, re-verify before claiming, UNVERIFIED label kept | Same oracle/feedback/repair/re-verify in async finalize path | Equivalent modulo async timing (above) |
| Router | Provisional choice governs reasoning compute only; final route after calc/citation/code evidence; learns from verified outcome in finalize | Provisional choice governs compute only; final route after calc/citation evidence in finalize and code evidence in async path; learns from verified outcome there (process-time proxy learn removed) | Equivalent (router-after-evidence added StanPress-side this round) |
| Voting / diverse candidate | Fluency variants + calculator-verified rendering candidate with evidence bonus bypassing drift gate; reasoning checkpoint failures penalise varied candidates + calibrated confidence | Same diverse candidate + evidence bonus + drift bypass; same checkpoint penalty | Equivalent (added StanPress-side this round) |
| Reasoning core | 100M Chimera-formula core, presets Off/1B/4B/9B, calculator checkpoints | Same core/presets/checkpoints, lazy module | Equivalent |

## Latency fixes this round (both repos, same root-cause class)

- **KeimKern:** corpus TSV parse was ~6.5 s CPU per process; 8 bench
  runners on 1.5 CPUs took 32–42 s each, blew the 20 s first-case
  timeout, and looped kill/restart/re-parse with zero progress.
  Fixes: checksummed binary sidecar cache (`.kbin`, keyed to TSV
  length+mtime, atomic write, TSV fallback on any mismatch) —
  load 6.74 s → 0.167 s single, 8-way wall 42 s → 1.45 s, identical
  bonuses; batch `mc_bonuses`; reusable thread-local score buffer;
  precomputed BM25 doc denominators; runner ready-handshake so
  startup load is never charged to a case timeout; eval binds the
  `.kbin` read-only and waits on the handshake with a separate
  startup budget.
- **StanPress:** no large corpus, but the same class: `Bm25.add`
  recomputed the corpus token total on every add (O(N²) index
  build) and `Bm25.search` linearly scanned every doc recomputing
  doc lengths per query — now an inverted index with precomputed
  lengths, identical scores/order; `mcBonus` re-ran the question
  search (including `Brain.think`) per choice — now batch
  `mcBonuses` for both the site KB and `CorpusIndex`, identical
  values; posting lookups binary-searched instead of linear filter.
