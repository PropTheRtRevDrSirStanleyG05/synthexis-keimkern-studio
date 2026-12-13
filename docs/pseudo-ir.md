# Pseudo-AI IR round (Google-chat items, pre-release)

Stanley, 2026-12-12: add the promising items from the Google
chat quickly before releasing. Only missing mechanisms were
implemented — PPM/HDC/BM25/SAT/genetic/MCTS/HTN already in
tree were not duplicated. Code: `src/pseudo_ir.rs`, wired
into cascade `Tier::Pseudo` (explicit shapes, anti-hijack)
and registered in `lib.rs`. Bench:
`examples/pseudo_ir_bench.rs`. Tests: 11 in-module
(22 runs incl. cascade path-include).

| Mechanism | What it does | Shape / API |
|---|---|---|
| mmap FM-index | BWT backward-search count + sampled-SA locate; serialized flat blob, zero-copy `FmView` over mmap'd bytes (`MappedFile`, real unix mmap, read fallback) | `fm count: PAT in TEXT`, `FmIndex::build/view`, `FmView::count/locate` |
| Random Indexing | Sparse ternary index vectors, context accumulation, cosine semantics without trained embeddings | `similar: WORD`, `RandomIndexing::train/nearest` |
| E-graph | Equality saturation (const fold, identities, commutativity, distributivity-lite, a+a=2a), cheapest extraction | `simplify: EXPR` |
| CEGIS | Sketch holes enumerated, counterexample-guided vs oracle/examples | `cegis: x * ? + ? ; x=1->5, x=2->8` |
| ATN | Augmented transition network, registers, command -> structured IR | `atn: remind me to call mom tomorrow` |
| AIML/ChatScript | Wildcard patterns (`*`/`_`), that/topic, `<srai>`, `<star/>` | `aiml: my name is Stanley` |
| Case-based reasoning | Weighted frame retrieval, `{slot}` adaptation, retain/dedupe | `case: lang=rust,error=borrow` |
| Experience cache | HDC prompt hypervector (1024-bit) -> verified IR only | `experience: sort a list` |
| Compact IR protocol | Prefix-opcode IR encoding + `KEIMIR1` checksummed seeded-fallback packet | `ir: add(x * 3, 42)`, `fallback_packet/parse_fallback_packet` |
| Gate1/2/3 | Exact (>=0.98) -> pseudo (conf/coverage/verifier/novelty score) -> seeded fallback; wake-rate stats | `gate: pseudo=0.95 coverage=1 novelty=0 verifier=1` |

## Measured (bench, this host)

- FM-index: 26,000 B corpus, index 58,737 B, count exact
  (200), locate exact. Honest limit: checkpoint/sample
  overhead makes the index larger than a small corpus;
  the win is mmap residency (page cache, not heap) and
  O(pattern) count at large corpus scale, not compression
  at toy scale. A wavelet-tree Occ would shrink it.
- Random Indexing: sim(cat,dog)=0.867 vs sim(cat,quantum)
  =-0.052 after 8 training passes, resident 41,440 B.
- E-graph: `x*1+0 -> x`, `(x+2)+3 -> (x+5)`,
  `2*3+x*0 -> 6`; soundness spot-checked vs evaluation.
- CEGIS: `x*?+?` with one example + oracle converged to
  `((x*3)+2)` in 2 iterations, 1 counterexample.
- ATN: `remind(task("call mom"), when("tomorrow"))`.
- Compact IR: 15 B vs 16 B text on the bench expr (wins
  grow with expression size); packet roundtrip + corrupt
  packet rejected by checksum.
- Gates: Exact/Pseudo serve, Seeded escalates (score 0.13).

## Limits

Explicit payload shapes for most mechanisms (natural intent
routing into them is router work); AIML builtin set is
small; CBR/experience start empty and learn only from
verified/retained cases; e-graph rewrites are integer
identities only; CEGIS holes are integer constants (<=3).
Everything declines (fail-upward) outside coverage; Gate3
is the seeded expert via the compact-IR packet, verified
on return before serving.
