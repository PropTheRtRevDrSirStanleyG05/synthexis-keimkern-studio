# Pseudo-AI IR mechanisms

This 2026-12-12 update records mechanisms added to `src/pseudo_ir.rs` and wired into the Pseudo-AI cascade with explicit request shapes and fail-upward behavior. It complements the existing PPM/HDC/BM25/SAT/genetic/MCTS/HTN mechanisms rather than duplicating them. See `examples/pseudo_ir_bench.rs` for the local synthetic checks.

| Mechanism | What it does | Shape / API |
|---|---|---|
| mmap FM-index | BWT backward-search count and sampled-SA locate; flat serialized blob with zero-copy `FmView` over mapped bytes | `fm count: PAT in TEXT`, `FmIndex::build/view`, `FmView::count/locate` |
| Random Indexing | Sparse ternary index vectors and context accumulation for cosine similarity without trained embeddings | `similar: WORD`, `RandomIndexing::train/nearest` |
| E-graph | Equality saturation with bounded arithmetic rewrites and cheapest extraction | `simplify: EXPR` |
| CEGIS | Enumerates sketch holes and refines against examples or an oracle | `cegis: x * ? + ? ; x=1->5, x=2->8` |
| ATN | Augmented transition network with registers, mapping commands to structured IR | `atn: remind me to review the draft tomorrow` |
| AIML/ChatScript | Wildcard patterns (`*`/`_`), that/topic, `<srai>`, and `<star/>` substitution | `aiml: my name is Test User` |
| Case-based reasoning | Weighted frame retrieval, `{slot}` adaptation, and deduplicated retention | `case: lang=rust,error=borrow` |
| Experience cache | HDC prompt hypervector mapped to verified IR only | `experience: sort a list` |
| Confidence gate | Exact (>=0.98) -> covered Pseudo-AI (confidence and score thresholds) -> escalation | `GateSignals` / `gate_decide` |

## Measured checks

- FM-index: 26,000-byte corpus, 58,737-byte index, exact count (200) and locate results. The small-corpus index is larger than its input; the intended benefit is mmap residency and scalable count lookup, not toy-scale compression.
- Random Indexing: `sim(cat,dog)=0.867` and `sim(cat,quantum)=-0.052` after eight training passes; resident estimate 41,440 bytes.
- E-graph: `x*1+0 -> x`, `(x+2)+3 -> (x+5)`, and `2*3+x*0 -> 6`; soundness was spot-checked against evaluation.
- CEGIS: `x*?+?` converged to `((x*3)+2)` in two iterations with one counterexample.
- ATN: `remind(task("review the draft"), when("tomorrow"))`.
- Gate: exact and covered Pseudo-AI responses serve; a low-confidence example escalates (score 0.13).

## Limits

Most mechanisms require explicit payload shapes; natural-language routing into them is separate. The AIML builtin set is small. Case-based and experience stores start empty and retain only verified cases. E-graph rewrites cover bounded integer identities, and CEGIS holes are limited to integer constants in `[-4, 12]` with at most three holes. Outside coverage, mechanisms decline so the containing Pseudo-AI cascade can decide whether to escalate. This module does not generate model responses or execute external actions.
