# Low-RAM coding before Orion-Synthexis

Stanley (2026-12-12): predictive / non-AI mechanisms specifically for coding
at low RAM, before reaching Orion-Synthexis experts (1–2B active).

Module: `src/lowram_coding.rs` (wired `pub mod lowram_coding;`), bench:
`examples/lowram_coding_bench.rs`, GUI: `coding_panel` (egui; panel shows
index size, resident/RSS MB, resolved-without-experts %, tier + latency of
last answer, build-cache advice, LSP availability — call from Procedural
core tab at integration).

## Mechanisms

| Mechanism | How | RAM bound |
|---|---|---|
| On-disk repo index | streamed tree walk (64 KiB chunks, per-file cap, skip target/.git/node_modules); trigram postings (hashed, dedup/file) + symbol graph (defs + ref counts); save/load compact text format | source never retained; resident = postings+symbols only |
| AST cache | per-file summary (hash, symbols, brace depth/balance, lines); `changed_files()` re-hash invalidation | summary only |
| Symbol parsing | **real parsers**: `syn` for Rust (already a dependency), tree-sitter grammars for Python/JS/TS/TSX/Go/C/C++/Java (feature `tree-sitter-symbols`, default on desktop, C grammars excluded on Android). Defs carry kind, container (impl/trait/class), byte span, line/column, signature; `RepoIndex::definitions()` + diff context + cascade answers use them; index format KEIMIDX2 (v1 loads). Line-prefix heuristic retained ONLY as fallback (unsupported lang, Android, feature-off, parse failure) | defs + signatures in index (see measured) |
| Trigram search | posting intersection + streamed verification of candidates | candidates only |
| Diff-only context | parse unified diff → changed files, touched symbols + definitions + trigram neighbors, hard byte budget (default 8 KiB) for expert escalation | budget-capped |
| Affected-test selection | changed stems + symbol references in test files → test list + `cargo test --lib -- <filters>` | index only |
| Local completion | code-token trigram model + ROSA longest-suffix continuation over repo corpus, token cap | capped corpus |
| Patch verification sandbox | `git apply --check` (no mutation) + brace-delta balance; selected-test runner with timeout, explicit only | patch only |
| LSP integration | JSON-RPC stdio client for rust-analyzer (initialize/request framing), graceful absence → index fallback | subprocess |
| Streaming chunked editing | byte-range replace via temp file 64 KiB chunks + atomic rename; chunked reads | 64 KiB |
| Build cache awareness | target/ size sample, CARGO_INCREMENTAL, sccache detection, advice | — |

## Cascade

`LowRamCoder::answer`: symbol definition → index; `search …` → trigram;
`complete: …` → local completion (confidence ≥0.3); diff input → diff-only
context tier; else escalate to Orion-Synthexis. Stats track per-tier
resolution; `resolved_without_experts_pct()` is the headline metric.

## Measured

Bench on this repo (171 files, 4.18 MB source, host under parallel load):
index resident 2.81 MB, on-disk index 1.99 MB, 3,011 symbols, 39,413
trigrams, build 4.5 s contended, RSS delta 7.3 MB. Task mix 31 (20 symbol
lookups ~1–6 µs exact, 5 trigram searches 16–284 ms contended, 3
completions 2/3 local, 3 open-ended escalate): **87.1% resolved without
experts**, total resident 9.34 MB incl. 120k-token completion corpus,
RSS 35.7 MB. Diff context for a lib.rs change: 356 B. LSP rust-analyzer
not present on host (index fallback exercised). Resolution % reflects the
synthetic mix, not real coding sessions. Quality vs expert path:
index/search answers are exact (ground truth from repo); local completion
is pattern recall, not reasoning; open-ended/design tasks correctly
escalate. Tests 5/5 standalone (cargo queue contended by parallel rounds).

## Symbol parser: evaluation + measured (2026-12-12)

Choice: `syn` for Rust (zero marginal dependency — already used by
`workspace.rs`; exact items incl. impl/trait methods, nested mods, enum
variants) + tree-sitter for Python/JS/TS/Go/C/C++/Java. Alternatives
weighed: tree-sitter Rust grammar too (redundant with syn, dropped);
hand-written parsers per language (error-prone, the heuristic's failure
mode). Cost: 7 C grammars + tree-sitter core — standalone release binary
with all grammars + syn measured **9.4 MB stripped** (probe with Rust
grammar too: 9.6 MB; grammar tables dominate), clean grammar compile is
minutes on this contended 4-core host (cc per grammar), Android excluded
via target cfg with heuristic fallback there. Runtime: parse trees are
per-file and dropped; only `SymbolDef`s (name/kind/container/span/
signature) are retained.

Measured on this repo (175 files, 4.32 MB source, host load ~20-30 from
parallel rounds — wall times contended, user time small): parsers
syn 86 files, tree-sitter 16, heuristic 73 (md/toml/json/txt etc.);
**4,134 defs, 3,232 unique symbols** (heuristic era: 3,011 symbols on
171 files); index resident **3.54 MB** (was 2.81 MB — signatures/spans
cost ~0.7 MB, accounted in `resident_bytes`). Heuristic vs real on the
same files: heuristic 3,764 names, real 3,893; **118 heuristic-only**
(false positives: comments/strings/keywords) and **247 real-only**
(missed: impl/trait methods, nested, decorated, declarators). Tests 7/7
standalone harness (multi-language fixtures incl. C prototypes, C++
out-of-line methods, TS interfaces/arrow consts, Go methods; feature-off
Rust path verified). Full-repo cargo test queued behind parallel rounds.

## Limits

- Reference counts are token-frequency minus definition occurrences, not
  resolved references; LSP fills precision when rust-analyzer exists.
- Signature is the definition's first source line segment (capped 160
  chars), not a normalized type signature.
- Trigram index resident size scales with repo vocabulary; very large
  monorepos should shard by directory (format supports per-root indexes).
- Patch sandbox verifies applicability, not semantics; selected tests are
  the semantic check and run only on explicit request.
- Completion corpus cap trades recall for RAM; ROSA scan is linear in
  corpus (bounded by cap).
