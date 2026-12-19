# Pseudo-AI corpus retrieval grounding

Real encyclopaedia retrieval for Pseudo-AI: a BM25 inverted index over
Simple English Wikipedia, used to ground multiple-choice scoring and
fact answers in retrieved text instead of hand-written knowledge alone.

**No benchmark contamination:** the corpus is a general encyclopaedia
snapshot. No benchmark questions, answers, or derived data are trained
on, stored, or consulted anywhere in this pipeline.

## Pieces

| Piece | What |
|---|---|
| `src/pseudo_corpus.rs` | std-only Rust module (no external crates): lazy once-only load, BM25 index, `search` / `mc_bonus` / `fact_answer` |
| `scripts/build_corpus_index.py` | downloads the corpus and writes the TSV index (needs `pyarrow`) |
| `~/workspace/pseudo-corpus/simplewiki.index.tsv` | the built index — **outside the repo, never committed** (parquet cache sits next to it) |

Integration (parent): add `pub mod pseudo_corpus;` to `lib.rs`, then
call the free functions. Warm up once with `pseudo_corpus::available()`
before latency-sensitive work — the first call of any entry point loads
and indexes the whole corpus.

## Corpus and licence

Source: Hugging Face `wikimedia/wikipedia`, config `20231101.simple`
(Simple English Wikipedia snapshot), one parquet shard
(`20231101.simple/train-00000-of-00001.parquet`, 156.9 MB).

Wikipedia article text is licensed **CC BY-SA 3.0 / 4.0**,
© Wikipedia contributors. The index is a local derivative for retrieval
grounding; if it is ever redistributed, keep attribution to Wikipedia
contributors and share alike under the same licence. The builder script
and Rust loader are project code.

Builder behaviour: whitespace-collapsed article opening truncated to
1500 chars at a sentence/word boundary; disambiguation pages, list
pages (title or "This is a list…" openings), namespace pages and
near-empty stubs skipped; citation markers stripped; atomic write.

Measured build (2026-12-19, this host): 241,787 rows read,
**236,742 articles kept** (skipped: 3,098 list, 1,938 disambiguation,
9 too short), index **155.8 MB**, avg 638 text chars/article (Simple
Wikipedia articles are short), build 28–58 s depending on host load
plus ~10 s download. Rebuilds reuse the cached parquet.

```sh
python3 scripts/build_corpus_index.py            # default out path
python3 scripts/build_corpus_index.py --limit 100 --out /tmp/smoke.tsv
```

## Index format

TSV, one article per line: `title <TAB> text`. Fields escape `\\`,
`\t`, `\r`, `\n`, so every record is one physical line. Any corpus in
this format works — point `KEIM_CORPUS_INDEX` at it.

Path resolution in the loader:

1. `$KEIM_CORPUS_INDEX` if set (explicit: no fallback if missing),
2. `$HOME/workspace/pseudo-corpus/simplewiki.index.tsv`,
3. `./pseudo-corpus/simplewiki.index.tsv`.

No file / unparseable file ⇒ unavailable: `available()` false,
`search()` empty, `mc_bonus()` 0.0, `fact_answer()` None. Callers can
add corpus signals unconditionally.

## Index design

- Tokenisation: ASCII-lowercase, alphanumeric runs, ~145 stopwords
  (including question filler: known/called/named/…), light suffix
  stemming (running→run, cities/city→cit, histories/history→histor).
  Stemming only truncates, so it is allocation-free while indexing and
  identical on documents and queries.
- BM25 (k1=1.2, b=0.45 — gentler length norm than textbook 0.75, or
  stub articles outrank substantive ones), Robertson IDF, title terms
  indexed ×2, then title-match re-ranking of the candidate pool
  (exact-title ×1.6, all-query-terms-in-title ×1.3) so entity lookup
  returns the entity's own article.
- Postings packed `(doc_id << 4) | min(tf, 15)` in one flat `Vec<u32>`;
  vocabulary sorted for binary-search lookup (no hashmap stays
  resident); posting scans capped (stride-sampled beyond 150k).
- Article text stays **on disk**: snippets/facts are read by file
  offset on demand. Only postings + vocabulary + titles + doc lengths
  are resident.

Measured on the built corpus (release, host under parallel load):
236,742 docs, **resident ≈ 68 MB**, load+index 14–22 s one-time,
`search` ≈ 0.8 ms, `mc_bonus` ≈ 1–3 ms per choice.

## API

```rust
pub fn available() -> bool
pub fn doc_count() -> usize
pub fn search(query: &str, limit: usize) -> Vec<(String, String, f64)> // title, snippet, score
pub fn mc_bonus(question: &str, choice: &str) -> f64                    // [-1, 3], 0 = no signal
pub fn fact_answer(question: &str) -> Option<String>
pub fn resident_bytes() -> usize
```

`Corpus` is also public (`from_documents`, `from_tsv_str`, `load`,
same methods) for tests and synthetic use, plus
`Corpus::mc_components` returning the bonus breakdown
(coverage / choice-doc / phrase / confidence) for diagnostics.

### `mc_bonus` semantics

Three signals, combined `support = 0.5·coverage + 0.3·choice_doc +
0.2·phrase`, mapped to `confidence · (−1 + 4·support)` ∈ [−1, 3]:

1. **Coverage** — IDF-weighted presence of the choice's content terms
   in the top-32 documents retrieved for the question.
2. **Choice-doc** — question-term coverage of the choice's *own*
   article (whole article + best sentence). This is what discriminates
   where co-occurrence saturates: every planet name co-occurs with
   "planet" documents, but only Mars's article says "red". Includes a
   superlative-contradiction penalty ("second largest" vs a "largest"
   question halves the signal).
3. **Phrase** — exact choice phrase / title match in top question docs.

`confidence` scales with the top BM25 score, so weak retrieval gives
~0 rather than a confident penalty. Returns exactly 0.0 when the corpus
is unavailable, the question retrieves nothing, or the choice has no
content terms of its own ("all of the above", or terms already in the
question). Explicitly negated questions ("NOT", "except", "false",
"incorrect", "never") flip the sign at 0.7 strength internally —
**callers must not flip again**.

Suggested use: add `mc_bonus` per choice to the existing choice score
(it is already on a roughly logit-like scale; tune the multiplier
against the benchmark harness, not by hand).

### `fact_answer` semantics

Conservative extractive sentence from the top-10 retrieved documents:
must cover ≥55% of the question's IDF-weighted content terms (or be
the first sentence of the article the question names), pass
link-list/navigation-fragment filters, and be 25–340 chars. Returns
None rather than guessing. Treat `Some(sentence)` as grounded
evidence, not certainty: the sentence is verbatim corpus text and can
be true-but-not-the-answer (e.g. a departmental-capital sentence for a
national-capital question).

## Measured behaviour (invented general-knowledge examples)

```
capital of France?      Paris 2.35  London 0.72  Berlin −0.15  Madrid −0.15
Red Planet?             Mars 2.14   Venus 1.97   Jupiter 1.92  Saturn 0.57
painted Mona Lisa?      Leonardo da Vinci 2.36, others ≈ −0.6
largest ocean?          Pacific 2.43  Atlantic 1.87  Arctic 1.82  Indian 1.78
gas plants absorb?      Oxygen 2.41  Carbon dioxide 2.11   ← inverted, see limits
NOT a primary colour?   all −1.00 (no discrimination; ambiguous in corpus)
fact "largest planet"   "Jupiter is the largest planet in the Solar System."
fact "Romeo and Juliet" "Romeo and Juliet is a play written by William Shakespeare."
```

## Known limits

- Coverage saturates at 1.0 for most plausible choices; discrimination
  comes mainly from choice-doc + phrase. Margins between plausible
  choices are often small — this is one signal among several, not an
  oracle.
- Bag-of-words: no word order, negation scope, or verb-argument
  structure ("gas plants absorb" ranks Oxygen over Carbon dioxide
  because both articles discuss plants/photosynthesis/gas).
- Only the first ~1500 chars of each article are indexed, and Simple
  English Wikipedia is shallower than full English Wikipedia —
  technical/specialist topics may simply be absent (then bonus ≈ 0 or
  mildly negative for all choices, which is safe).
- Load is one-time but not instant (14–22 s, 68 MB resident). On
  low-RAM targets, consider a smaller `--max-chars` rebuild or gating
  on `available()` + `resident_bytes()`.

## Tests

10 in-module tests, synthetic in-memory index only (no file/env
dependence): BM25 ranking, entity lookup, stemming, mc_bonus favouring
supported choices / zero-signal cases / negation flip, fact extraction
+ refusal to guess, empty-corpus all-zero, TSV escape round-trip,
stopword sortedness, resident bytes. Standalone check:

```sh
rustc --edition=2021 --test -O src/pseudo_corpus.rs -o /tmp/pseudo_corpus_test
/tmp/pseudo_corpus_test   # 10 passed
```
