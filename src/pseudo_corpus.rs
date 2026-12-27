//! Real corpus retrieval grounding for Pseudo-AI.
//!
//! A BM25 inverted index over a local encyclopaedia corpus (Simple
//! English Wikipedia, built by `scripts/build_corpus_index.py`; see
//! `docs/pseudo-corpus.md`). This is general reference text used for
//! retrieval grounding only -- no benchmark questions or answers are
//! trained on, stored, or consulted anywhere in this module.
//!
//! Index file format (TSV, one article per line):
//!
//! ```text
//! title <TAB> text
//! ```
//!
//! Fields escape `\\`, `\t`, `\r`, `\n`. `text` is the article opening
//! truncated to ~1500 chars by the builder script.
//!
//! The corpus is loaded lazily, exactly once, on first use
//! (`available()` / `search()` / ...). Path resolution:
//!
//! 1. `$KEIM_CORPUS_INDEX` if set (explicit: no fallback if missing),
//! 2. `$HOME/workspace/pseudo-corpus/simplewiki.index.tsv`,
//! 3. `./pseudo-corpus/simplewiki.index.tsv`.
//!
//! If no file exists or it cannot be parsed, every entry point degrades
//! to "unavailable": `available()` is false, `search()` is empty,
//! `mc_bonus()` is 0.0, `fact_answer()` is None. Callers can therefore
//! add corpus signals unconditionally.
//!
//! Memory: article text stays on disk (snippets/facts are read by file
//! offset on demand); only postings, vocabulary, titles and doc lengths
//! are resident. `resident_bytes()` reports the in-memory estimate.
//!
//! Startup latency (2026-12-26): parsing + indexing the 149 MB TSV
//! costs ~6.5 s of CPU per process; with 8 worker processes on a
//! 1.5-CPU host that became 32-42 s each, so every worker blew its
//! first-case timeout, was killed, restarted and re-parsed forever
//! (zero progress). The parsed index is therefore cached in a compact
//! binary sidecar (`<index>.kbin`, checksummed, keyed to the TSV's
//! length + mtime): the first process to load a TSV writes it
//! atomically (best effort), later processes deserialize it in a
//! fraction of a second and share it through the OS page cache.
//! `KEIM_CORPUS_CACHE=off` disables the sidecar;
//! `KEIM_CORPUS_CACHE_PATH` overrides its location. Any mismatch or
//! corruption falls back to the TSV parse -- the cache can only ever
//! change load time, never results. Warm up once (e.g. call
//! `available()`) before latency-sensitive work.
//!
//! No external crates: std only, so the module also compiles and tests
//! standalone (`rustc --edition=2021 --test src/pseudo_corpus.rs`).

use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::OnceLock;

/// BM25 parameters (standard Robertson values).
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.45; // gentler than textbook 0.75: stub articles otherwise outrank substantive ones
/// Title terms are indexed this many times (title match boost).
const TITLE_BOOST: usize = 2;
/// Hard caps so a hostile/huge index file cannot exhaust memory.
const MAX_DOCS: usize = 2_000_000;
const MAX_LINE_BYTES: usize = 256 * 1024;
/// Max postings scanned per query term (stride-sampled beyond this).
const MAX_POSTING_SCAN: usize = 150_000;
/// Docs retrieved to judge multiple-choice support.
const MC_RETRIEVE: usize = 32;

// ---------------------------------------------------------------------
// Small FxHash-style hasher (std SipHash is needlessly slow for the
// tens of millions of term lookups during index build).
// ---------------------------------------------------------------------

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.add(u64::from_le_bytes(buf));
        }
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(n as u64);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

// ---------------------------------------------------------------------
// Tokenisation: ASCII-lowercase, alphanumeric runs, stopwords, light
// suffix stemming. Stemming only ever truncates, so a stem is always a
// slice of the token (no allocation while indexing) and is applied
// identically to documents and queries, which is what makes it work.
// ---------------------------------------------------------------------

const STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "according",
    "after",
    "again",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "below",
    "between",
    "both",
    "but",
    "by",
    "called",
    "can",
    "could",
    "described",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "example",
    "few",
    "following",
    "for",
    "form",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "kind",
    "known",
    "made",
    "make",
    "makes",
    "many",
    "me",
    "mean",
    "means",
    "more",
    "most",
    "much",
    "my",
    "name",
    "named",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "out",
    "over",
    "own",
    "refers",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "type",
    "under",
    "until",
    "up",
    "us",
    "use",
    "used",
    "using",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
];

fn is_stopword(token: &str) -> bool {
    // STOPWORDS is sorted; binary search keeps indexing allocation-free.
    STOPWORDS.binary_search(&token).is_ok()
}

/// Light suffix stemmer (truncation only). Examples: running->run,
/// stopped->stop, falling->fall, cities->cit, city->cit,
/// histories->histor, history->histor, gases->gas, species->speci.
fn stem(token: &str) -> &str {
    let b = token.as_bytes();
    let n = b.len();
    if n <= 3 || !token.is_ascii() {
        return token;
    }
    let ends = |suf: &str| token.ends_with(suf);
    if ends("ies") && n > 4 {
        return &token[..n - 3];
    }
    if ends("ing") && n > 5 {
        return dedup_double(&token[..n - 3]);
    }
    if ends("ed") && n > 4 {
        return dedup_double(&token[..n - 2]);
    }
    if ends("es") && n > 4 {
        return &token[..n - 2];
    }
    if ends("ly") && n > 5 {
        return &token[..n - 2];
    }
    if ends("s") && !ends("ss") && n > 3 {
        return &token[..n - 1];
    }
    if ends("y") && n > 3 && !matches!(b[n - 2], b'a' | b'e' | b'i' | b'o' | b'u') {
        return &token[..n - 1];
    }
    token
}

/// running->runn->run, stopped->stopp->stop; but falling->fall stays
/// (ll/ss/ff are genuine doubles, not inflection artefacts).
fn dedup_double(s: &str) -> &str {
    let b = s.as_bytes();
    let n = b.len();
    if n >= 2
        && b[n - 1] == b[n - 2]
        && matches!(
            b[n - 1],
            b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't' | b'z'
        )
    {
        &s[..n - 1]
    } else {
        s
    }
}

/// Call `f` for every content term (stemmed, stopwords removed) in
/// `lowered`, which must already be ASCII-lowercased.
fn for_each_term<'a>(lowered: &'a str, mut f: impl FnMut(&'a str)) {
    // ASCII fast path (the overwhelming majority of corpus text):
    // byte loop instead of char_indices + unicode alphanumeric tables.
    if lowered.is_ascii() {
        let bytes = lowered.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphanumeric() {
                let s = i;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let raw = &lowered[s..i];
                if raw.len() <= 40
                    && !(raw.len() == 1 && !raw.as_bytes()[0].is_ascii_digit())
                    && !(raw.len() <= 10 && is_stopword(raw))
                {
                    f(stem(raw));
                }
            } else {
                i += 1;
            }
        }
        return;
    }
    let mut start: Option<usize> = None;
    let flush = |s: usize, e: usize, f: &mut dyn FnMut(&'a str)| {
        let raw = &lowered[s..e];
        if raw.len() > 40 {
            return;
        }
        if raw.len() == 1 && !raw.as_bytes()[0].is_ascii_digit() {
            return;
        }
        if is_stopword(raw) {
            return;
        }
        f(stem(raw));
    };
    for (i, c) in lowered.char_indices() {
        if c.is_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            flush(s, i, &mut f);
        }
    }
    if let Some(s) = start.take() {
        flush(s, lowered.len(), &mut f);
    }
}

/// Content terms of a query/choice/question, deduplicated, order kept.
fn query_terms(text: &str) -> Vec<String> {
    let mut lowered = text.to_string();
    lowered.make_ascii_lowercase();
    let mut out: Vec<String> = Vec::new();
    for_each_term(&lowered, |t| {
        if !out.iter().any(|x| x == t) {
            out.push(t.to_string());
        }
    });
    out
}

fn unescape(field: &str) -> std::borrow::Cow<'_, str> {
    if !field.contains('\\') {
        return std::borrow::Cow::Borrowed(field);
    }
    let mut out = String::with_capacity(field.len());
    let mut chars = field.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    std::borrow::Cow::Owned(out)
}

// ---------------------------------------------------------------------
// Corpus
// ---------------------------------------------------------------------

struct TermEntry {
    term: Box<str>,
    /// Slice of `Corpus::postings`: packed `(doc_id << 4) | min(tf, 15)`,
    /// sorted by doc_id.
    start: u32,
    len: u32,
    idf: f32,
}

enum TextStore {
    /// Synthetic / in-memory corpus: concatenated texts + offsets.
    Memory { blob: Vec<u8>, offsets: Vec<u32> },
    /// File-backed corpus: text read on demand by byte offset so the
    /// article bodies are not resident (page cache only).
    File {
        path: PathBuf,
        #[cfg(unix)]
        file: File,
        offsets: Vec<u64>,
        lens: Vec<u32>,
    },
}

/// A BM25 index over a set of (title, text) documents.
pub struct Corpus {
    /// Vocabulary sorted by term (binary-search lookup; no hashmap
    /// needs to stay resident after building).
    terms: Vec<TermEntry>,
    postings: Vec<u32>,
    doc_len: Vec<u16>,
    /// Precomputed BM25 denominator term per doc:
    /// `BM25_K1 * (1 - B + B * dl / avgdl)` (identical float value to
    /// computing it per posting, computed once).
    doc_denom: Vec<f32>,
    avgdl: f32,
    title_blob: Vec<u8>,
    title_offsets: Vec<u32>, // len = docs + 1
    texts: TextStore,
}

struct Builder {
    intern: FxMap<String, u32>,
    term_postings: Vec<Vec<u32>>,
    doc_len: Vec<u16>,
    total_len: u64,
    title_blob: Vec<u8>,
    title_offsets: Vec<u32>,
    lowered: String,
    doc_term_ids: Vec<u32>,
    scratch_ids: Vec<u32>,
}

impl Builder {
    fn new() -> Self {
        Builder {
            intern: FxMap::default(),
            term_postings: Vec::new(),
            doc_len: Vec::new(),
            total_len: 0,
            title_blob: Vec::new(),
            title_offsets: vec![0],
            lowered: String::new(),
            doc_term_ids: Vec::new(),
            scratch_ids: Vec::new(),
        }
    }

    fn add_doc(&mut self, title: &str, text: &str) {
        let doc_id = self.doc_len.len() as u32;
        self.title_blob.extend_from_slice(title.as_bytes());
        self.title_offsets.push(self.title_blob.len() as u32);

        self.doc_term_ids.clear();
        // Title terms, boosted by repetition. The lowered buffer is
        // taken out of self so term slices can be interned (which
        // needs &mut self) without a borrow conflict or allocation.
        self.lowered.clear();
        self.lowered.push_str(title);
        self.lowered.make_ascii_lowercase();
        let lowered = std::mem::take(&mut self.lowered);
        self.scratch_ids.clear();
        {
            let scratch = &mut self.scratch_ids;
            // Split borrow: intern via a raw reborrow of the map fields.
            let intern = &mut self.intern;
            let postings = &mut self.term_postings;
            for_each_term(&lowered, |t| {
                let id = match intern.get(t) {
                    Some(&id) => id,
                    None => {
                        let id = postings.len() as u32;
                        intern.insert(t.to_string(), id);
                        postings.push(Vec::new());
                        id
                    }
                };
                scratch.push(id);
            });
        }
        self.lowered = lowered;
        for _ in 0..TITLE_BOOST {
            self.doc_term_ids.extend_from_slice(&self.scratch_ids);
        }
        // Body terms, same pattern, appended straight to doc_term_ids.
        self.lowered.clear();
        self.lowered.push_str(text);
        self.lowered.make_ascii_lowercase();
        let lowered = std::mem::take(&mut self.lowered);
        {
            let doc_ids = &mut self.doc_term_ids;
            let intern = &mut self.intern;
            let postings = &mut self.term_postings;
            for_each_term(&lowered, |t| {
                let id = match intern.get(t) {
                    Some(&id) => id,
                    None => {
                        let id = postings.len() as u32;
                        intern.insert(t.to_string(), id);
                        postings.push(Vec::new());
                        id
                    }
                };
                doc_ids.push(id);
            });
        }
        self.lowered = lowered;

        let dl = self.doc_term_ids.len();
        self.doc_len.push(dl.min(u16::MAX as usize) as u16);
        self.total_len += dl as u64;

        self.doc_term_ids.sort_unstable();
        let mut i = 0;
        while i < self.doc_term_ids.len() {
            let term_id = self.doc_term_ids[i];
            let mut j = i + 1;
            while j < self.doc_term_ids.len() && self.doc_term_ids[j] == term_id {
                j += 1;
            }
            let tf = ((j - i) as u32).min(15);
            self.term_postings[term_id as usize].push((doc_id << 4) | tf);
            i = j;
        }
    }

    fn finish(self, texts: TextStore) -> Corpus {
        let n_docs = self.doc_len.len();
        let avgdl = if n_docs > 0 {
            self.total_len as f32 / n_docs as f32
        } else {
            0.0
        };
        // Flatten postings in sorted-term order for binary search.
        let mut order: Vec<(String, u32)> = self.intern.into_iter().collect();
        order.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let total_postings: usize = self.term_postings.iter().map(|p| p.len()).sum();
        let mut postings: Vec<u32> = Vec::with_capacity(total_postings);
        let mut terms: Vec<TermEntry> = Vec::with_capacity(order.len());
        let n = n_docs as f32;
        for (term, id) in order {
            let plist = &self.term_postings[id as usize];
            let df = plist.len() as f32;
            // Robertson IDF, floored positive by the +1 form.
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            terms.push(TermEntry {
                term: term.into_boxed_str(),
                start: postings.len() as u32,
                len: plist.len() as u32,
                idf,
            });
            postings.extend_from_slice(plist);
        }
        let doc_denom = doc_denoms(&self.doc_len, avgdl);
        Corpus {
            terms,
            postings,
            doc_len: self.doc_len,
            doc_denom,
            avgdl,
            title_blob: self.title_blob,
            title_offsets: self.title_offsets,
            texts,
        }
    }
}

fn doc_denoms(doc_len: &[u16], avgdl: f32) -> Vec<f32> {
    doc_len
        .iter()
        .map(|&dl| BM25_K1 * (1.0 - BM25_B + BM25_B * dl as f32 / avgdl.max(1.0)))
        .collect()
}

/// Breakdown of a multiple-choice corpus bonus; see
/// `Corpus::mc_components`.
#[derive(Debug, Clone, Copy, Default)]
pub struct McComponents {
    /// IDF-weighted choice-term coverage in question-retrieved docs.
    pub coverage: f64,
    /// Question coverage of the choice's own article.
    pub choice_doc: f64,
    /// Exact-phrase / title support in top question docs.
    pub phrase: f64,
    /// Retrieval confidence in [0, 1].
    pub confidence: f64,
    /// Final bounded bonus in [-1, 3].
    pub bonus: f64,
}

/// Question-side MC state shared across choices (see `mc_bonuses`).
struct McPrepared {
    q_terms: Vec<String>,
    q_docs: Vec<(u32, f64)>,
    weights: Vec<f64>,
    confidence: f64,
    /// (normalised title, normalised title+text) for top-8 q_docs.
    phrase_docs: Vec<(String, String)>,
}

/// Read one line storing at most `cap` bytes. Returns
/// `(total_line_bytes_including_newline, over_cap)`, or `None` at
/// EOF. The cap is enforced *while* reading — an over-cap line is
/// drained in bounded chunks and never allocated whole, so a
/// hostile multi-gigabyte single line cannot exhaust memory before
/// the length check runs (the previous `read_line` + post-check
/// allocated the entire line first).
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    cap: usize,
) -> std::io::Result<Option<(usize, bool)>> {
    buf.clear();
    let mut total = 0usize;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return if total == 0 {
                Ok(None)
            } else {
                Ok(Some((total, total > cap)))
            };
        }
        let (take, done) = match chunk.iter().position(|&b| b == b'\n') {
            Some(i) => (i + 1, true),
            None => (chunk.len(), false),
        };
        if buf.len() < cap {
            let keep = take.min(cap - buf.len());
            buf.extend_from_slice(&chunk[..keep]);
        }
        total = total.saturating_add(take);
        reader.consume(take);
        if done {
            return Ok(Some((total, total > cap)));
        }
    }
}

impl Corpus {
    /// An empty corpus: every query degrades to "unavailable".
    pub fn empty() -> Corpus {
        Builder::new().finish(TextStore::Memory {
            blob: Vec::new(),
            offsets: vec![0],
        })
    }

    /// Build directly from in-memory documents (tests, synthetic use).
    pub fn from_documents(docs: Vec<(String, String)>) -> Corpus {
        let mut builder = Builder::new();
        let mut blob: Vec<u8> = Vec::new();
        let mut offsets: Vec<u32> = vec![0];
        for (title, text) in docs.iter().take(MAX_DOCS) {
            // Same per-line byte cap as the file loader, checked
            // before the text is copied into the resident blob.
            if title.len().saturating_add(text.len()) > MAX_LINE_BYTES {
                continue;
            }
            builder.add_doc(title, text);
            blob.extend_from_slice(text.as_bytes());
            offsets.push(blob.len() as u32);
        }
        builder.finish(TextStore::Memory { blob, offsets })
    }

    /// Build from TSV index content held in memory (same format as the
    /// index file). Malformed lines are skipped.
    pub fn from_tsv_str(tsv: &str) -> Corpus {
        let mut docs = Vec::new();
        for line in tsv.lines() {
            if docs.len() >= MAX_DOCS {
                break;
            }
            if line.len() > MAX_LINE_BYTES {
                continue;
            }
            if let Some((title, text)) = line.split_once('\t') {
                docs.push((unescape(title).into_owned(), unescape(text).into_owned()));
            }
        }
        Corpus::from_documents(docs)
    }

    /// Load an index file: binary sidecar cache when present and
    /// valid for this exact TSV (length + mtime), else parse the TSV
    /// and write the sidecar for next time (best effort, atomic).
    /// Article text stays on disk either way. Results are identical
    /// on both paths; only load time differs.
    pub fn load(path: &std::path::Path) -> Option<Corpus> {
        if cache_enabled() {
            if let Some(corpus) = load_binary_cache(path) {
                return Some(corpus);
            }
            let corpus = Corpus::load_tsv(path)?;
            save_binary_cache(path, &corpus);
            return Some(corpus);
        }
        Corpus::load_tsv(path)
    }

    /// Parse and index a TSV index file directly (no binary cache).
    pub fn load_tsv(path: &std::path::Path) -> Option<Corpus> {
        let file = File::open(path).ok()?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut builder = Builder::new();
        let mut offsets: Vec<u64> = Vec::new();
        let mut lens: Vec<u32> = Vec::new();
        let mut raw: Vec<u8> = Vec::new();
        let mut pos: u64 = 0;
        loop {
            if builder.doc_len.len() >= MAX_DOCS {
                break;
            }
            let Some((read, over_cap)) =
                read_bounded_line(&mut reader, &mut raw, MAX_LINE_BYTES).ok()?
            else {
                break; // EOF
            };
            let line_start = pos;
            pos += read as u64;
            if over_cap {
                continue;
            }
            let line = std::str::from_utf8(&raw).ok()?;
            let trimmed = line.trim_end_matches(['\n', '\r']);
            let Some(tab) = trimmed.find('\t') else {
                continue;
            };
            let title = unescape(&trimmed[..tab]);
            let raw_text = &trimmed[tab + 1..];
            if title.is_empty() || raw_text.is_empty() {
                continue;
            }
            let text = unescape(raw_text);
            builder.add_doc(&title, &text);
            // Byte range of the (still-escaped) text field in the file;
            // unescaped again on read. Escapes are rare and short.
            offsets.push(line_start + (tab + 1) as u64);
            lens.push(raw_text.len() as u32);
        }
        if builder.doc_len.is_empty() {
            return None;
        }
        let texts = TextStore::File {
            path: path.to_path_buf(),
            #[cfg(unix)]
            file: File::open(path).ok()?,
            offsets,
            lens,
        };
        Some(builder.finish(texts))
    }

    pub fn doc_count(&self) -> usize {
        self.doc_len.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    fn term_entry(&self, term: &str) -> Option<&TermEntry> {
        self.terms
            .binary_search_by(|e| e.term.as_ref().cmp(term))
            .ok()
            .map(|i| &self.terms[i])
    }

    fn title(&self, doc: u32) -> &str {
        let s = self.title_offsets[doc as usize] as usize;
        let e = self.title_offsets[doc as usize + 1] as usize;
        std::str::from_utf8(&self.title_blob[s..e]).unwrap_or("")
    }

    fn text(&self, doc: u32) -> String {
        match &self.texts {
            TextStore::Memory { blob, offsets } => {
                let s = offsets[doc as usize] as usize;
                let e = offsets[doc as usize + 1] as usize;
                String::from_utf8_lossy(&blob[s..e]).into_owned()
            }
            TextStore::File {
                path,
                #[cfg(unix)]
                file,
                offsets,
                lens,
            } => {
                let off = offsets[doc as usize];
                let len = lens[doc as usize] as usize;
                let mut buf = vec![0u8; len];
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    if file.read_exact_at(&mut buf, off).is_err() {
                        return String::new();
                    }
                }
                #[cfg(not(unix))]
                {
                    use std::io::{Read, Seek, SeekFrom};
                    let Ok(mut f) = File::open(path) else {
                        return String::new();
                    };
                    if f.seek(SeekFrom::Start(off)).is_err() || f.read_exact(&mut buf).is_err() {
                        return String::new();
                    }
                }
                let _ = path;
                unescape(&String::from_utf8_lossy(&buf)).into_owned()
            }
        }
    }

    /// BM25 over pre-tokenised terms. Returns (doc_id, score) sorted
    /// by score descending, doc_id ascending on ties.
    fn search_terms(&self, terms: &[String], limit: usize) -> Vec<(u32, f64)> {
        if terms.is_empty() || self.is_empty() || limit == 0 {
            return Vec::new();
        }
        let n = self.doc_count();
        // Reusable per-thread score buffer with generation stamps:
        // allocating + zeroing a fresh vec![0f32; n_docs] (~1 MB at
        // 236k docs) on every search was pure overhead; only touched
        // docs are ever read, and the stamp marks them for this call.
        // No nested search_terms call happens while the borrow is held
        // (title re-ranking below only tokenises titles).
        thread_local! {
            static SCORES: std::cell::RefCell<(Vec<f32>, Vec<u32>, u32)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new(), 0)) };
        }
        SCORES.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (scores, stamps, gen) = &mut *guard;
            if scores.len() < n {
                scores.resize(n, 0.0);
                stamps.resize(n, 0);
            }
            *gen = gen.wrapping_add(1);
            if *gen == 0 {
                stamps.iter_mut().for_each(|x| *x = 0);
                *gen = 1;
            }
            let gen = *gen;
            let mut touched: Vec<u32> = Vec::new();
            for term in terms {
                let Some(entry) = self.term_entry(term) else {
                    continue;
                };
                // A term in over half the corpus carries almost no
                // signal; skip it when other terms can discriminate.
                if terms.len() > 1 && (entry.len as usize) > n / 2 {
                    continue;
                }
                let plist =
                    &self.postings[entry.start as usize..(entry.start + entry.len) as usize];
                let step = if plist.len() > MAX_POSTING_SCAN {
                    plist.len() / MAX_POSTING_SCAN + 1
                } else {
                    1
                };
                let mut i = 0;
                while i < plist.len() {
                    let packed = plist[i];
                    i += step;
                    let doc = packed >> 4;
                    let tf = (packed & 0xF) as f32;
                    let add =
                        entry.idf * (tf * (BM25_K1 + 1.0)) / (tf + self.doc_denom[doc as usize]);
                    if stamps[doc as usize] != gen {
                        stamps[doc as usize] = gen;
                        scores[doc as usize] = add;
                        touched.push(doc);
                    } else {
                        scores[doc as usize] += add;
                    }
                }
            }
            let cmp = |a: &u32, b: &u32| {
                scores[*b as usize]
                    .partial_cmp(&scores[*a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            };
            // Candidate pool for title re-ranking: pure BM25 lets
            // short documents that repeat a term outrank the entity's
            // own article (searching "mars" must surface the Mars
            // article), so exact/partial title matches get a
            // multiplicative boost.
            let pool = limit
                .saturating_mul(20)
                .max(100)
                .min(300)
                .min(touched.len());
            if touched.len() > pool {
                touched.select_nth_unstable_by(pool - 1, cmp);
                touched.truncate(pool);
            }
            let mut ranked: Vec<(u32, f64)> = touched
                .into_iter()
                .map(|doc| {
                    let title_terms = query_terms(self.title(doc));
                    let matched = terms.iter().filter(|t| title_terms.contains(t)).count();
                    let boost = if matched == terms.len() && title_terms.len() == terms.len() {
                        1.6 // the article IS the query entity
                    } else if matched == terms.len() {
                        1.3 // title contains every query term
                    } else if matched > 0 {
                        1.0 + 0.1 * matched as f64 / terms.len() as f64
                    } else {
                        1.0
                    };
                    (doc, scores[doc as usize] as f64 * boost)
                })
                .collect();
            ranked.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            ranked.truncate(limit);
            ranked
        })
    }

    /// Top documents for `query`: (title, snippet, BM25 score).
    pub fn search(&self, query: &str, limit: usize) -> Vec<(String, String, f64)> {
        let terms = query_terms(query);
        self.search_terms(&terms, limit)
            .into_iter()
            .map(|(doc, score)| {
                let text = self.text(doc);
                (
                    self.title(doc).to_string(),
                    make_snippet(&text, &terms),
                    score,
                )
            })
            .collect()
    }

    /// Retrieval support for one multiple-choice option, in [-1, 3].
    ///
    /// Retrieves the documents matching the question, then measures how
    /// strongly the choice's content terms co-occur in those documents
    /// (IDF-weighted coverage, title hits, exact-phrase hits). A choice
    /// the corpus supports in the question's context scores towards
    /// +3; a choice absent from that context scores towards -1 (scaled
    /// by retrieval confidence, so weak retrieval gives ~0 rather than
    /// a confident penalty). Returns 0.0 when the corpus is empty, the
    /// question retrieves nothing, or the choice has no content terms
    /// of its own (e.g. "all of the above", or terms already in the
    /// question) -- i.e. exactly when there is no signal to add.
    ///
    /// Explicitly negated questions ("which is NOT ...", "except",
    /// "false", "incorrect", "never") flip the sign at 0.7 strength:
    /// there, the unsupported choice is the expected answer.
    pub fn mc_bonus(&self, question: &str, choice: &str) -> f64 {
        self.mc_components(question, choice).bonus
    }

    /// Diagnostic breakdown of `mc_bonus` (coverage / choice-doc /
    /// phrase support, retrieval confidence, final bonus). All zero
    /// when there is no signal.
    pub fn mc_components(&self, question: &str, choice: &str) -> McComponents {
        match self.mc_prepare(question) {
            Some(prep) => self.mc_components_prepared(question, choice, &prep),
            None => McComponents::default(),
        }
    }

    /// Batch form of `mc_bonus` for all choices of one question.
    /// Question tokenisation, question retrieval, doc weights and the
    /// top-doc phrase haystacks are computed ONCE instead of once per
    /// choice (previously a 4-choice question ran the identical
    /// question search 4 times). Results are identical to calling
    /// `mc_bonus` per choice -- same terms, docs, weights and math.
    pub fn mc_bonuses(&self, question: &str, choices: &[&str]) -> Vec<f64> {
        match self.mc_prepare(question) {
            Some(prep) => choices
                .iter()
                .map(|c| self.mc_components_prepared(question, c, &prep).bonus)
                .collect(),
            None => vec![0.0; choices.len()],
        }
    }

    /// Question-side state shared by every choice of one MC question.
    fn mc_prepare(&self, question: &str) -> Option<McPrepared> {
        if self.is_empty() {
            return None;
        }
        let q_terms = query_terms(question);
        if q_terms.is_empty() {
            return None;
        }
        let q_docs = self.search_terms(&q_terms, MC_RETRIEVE);
        if q_docs.is_empty() {
            return None;
        }
        let top = q_docs[0].1;
        if top <= 0.0 {
            return None;
        }
        // Retrieval confidence: a strong top hit means the question
        // really is about something in the corpus.
        let confidence = top / (top + 3.0);
        // Sharpened doc weights, top doc = 1.
        let weights: Vec<f64> = q_docs
            .iter()
            .map(|(_, s)| {
                let r = s / top;
                r * r * r
            })
            .collect();
        // Normalised title + title/text haystack for the top docs,
        // once (phrase support scans these per choice).
        let phrase_docs: Vec<(String, String)> = q_docs
            .iter()
            .take(8)
            .map(|(doc, _)| {
                let title = self.title(*doc);
                (
                    normalised_phrase(title),
                    normalised_phrase(&format!("{} {}", title, self.text(*doc))),
                )
            })
            .collect();
        Some(McPrepared {
            q_terms,
            q_docs,
            weights,
            confidence,
            phrase_docs,
        })
    }

    fn mc_components_prepared(
        &self,
        question: &str,
        choice: &str,
        prep: &McPrepared,
    ) -> McComponents {
        let zero = McComponents::default();
        let q_terms = &prep.q_terms;
        let q_docs = &prep.q_docs;
        let weights = &prep.weights;
        let confidence = prep.confidence;
        // Choice terms that merely repeat the question carry no
        // discriminative signal for coverage, but the full choice is
        // still needed to find the choice's own article ("Pacific
        // Ocean" when "ocean" is already in the question).
        let raw_choice_terms = query_terms(choice);
        let mut c_terms: Vec<String> = raw_choice_terms
            .iter()
            .filter(|t| !q_terms.contains(t))
            .cloned()
            .collect();
        if c_terms.is_empty() {
            return zero;
        }
        // Keep the most discriminative choice terms.
        c_terms.sort_by(|a, b| {
            self.idf_of(b)
                .partial_cmp(&self.idf_of(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        c_terms.truncate(12);

        // IDF-weighted coverage of choice terms in the retrieved set.
        let mut covered = 0.0f64;
        let mut total_weight = 0.0f64;
        for term in &c_terms {
            let w = self.idf_of(term);
            total_weight += w;
            let Some(entry) = self.term_entry(term) else {
                continue; // unknown term: no support, full weight lost
            };
            let plist = &self.postings[entry.start as usize..(entry.start + entry.len) as usize];
            let mut presence = 0.0f64;
            for (idx, (doc, _)) in q_docs.iter().enumerate() {
                if let Ok(p) = plist.binary_search_by(|packed| (packed >> 4).cmp(doc)) {
                    let tf = (plist[p] & 0xF) as f64;
                    presence += weights[idx] * tf / (tf + 1.5);
                }
            }
            // Present in the top doc alone already counts substantially;
            // present across several top docs saturates.
            covered += w * (presence / 1.0).min(1.0);
        }
        let coverage = if total_weight > 0.0 {
            covered / total_weight
        } else {
            0.0
        };

        // Exact-phrase / title support in the top documents.
        let phrase = normalised_phrase(choice);
        let mut phrase_support = 0.0f64;
        if phrase.len() >= 3 {
            for (idx, (title_norm, hay_norm)) in prep.phrase_docs.iter().enumerate() {
                if *title_norm == phrase {
                    phrase_support = phrase_support.max(weights[idx]);
                    break;
                }
                if hay_norm.contains(&phrase) {
                    phrase_support = phrase_support.max(0.85 * weights[idx]);
                    break;
                }
            }
        }

        let choice_doc = self.choice_doc_signal(q_terms, &raw_choice_terms, &phrase);
        let support = (0.50 * coverage + 0.30 * choice_doc + 0.20 * phrase_support).clamp(0.0, 1.0);
        let mut bonus = confidence * (-1.0 + 4.0 * support);
        if is_negated_question(question) {
            bonus = -0.7 * bonus;
        }
        McComponents {
            coverage,
            choice_doc,
            phrase: phrase_support,
            confidence,
            bonus: bonus.clamp(-1.0, 3.0),
        }
    }

    /// Entity-centric verification: look at the choice's own article
    /// (title match preferred, else its top retrieved document) and
    /// measure how much of the question it answers -- IDF-weighted
    /// question-term coverage of the whole article, plus the best
    /// single sentence's coverage. This discriminates where plain
    /// co-occurrence saturates: every planet name co-occurs with
    /// "planet" documents, but only Mars's article says "Red Planet".
    fn choice_doc_signal(&self, q_terms: &[String], c_terms: &[String], phrase: &str) -> f64 {
        let docs = self.search_terms(c_terms, 5);
        if docs.is_empty() {
            return 0.0;
        }
        let doc = docs
            .iter()
            .find(|(d, _)| normalised_phrase(self.title(*d)) == phrase)
            .map(|(d, _)| *d)
            .unwrap_or(docs[0].0);
        let q_weight: f64 = q_terms.iter().map(|t| self.idf_of(t)).sum();
        if q_weight <= 0.0 {
            return 0.0;
        }
        // Whole-article coverage via postings lookup.
        let mut covered = 0.0f64;
        for term in q_terms {
            if let Some(entry) = self.term_entry(term) {
                let plist =
                    &self.postings[entry.start as usize..(entry.start + entry.len) as usize];
                if plist
                    .binary_search_by(|packed| (packed >> 4).cmp(&doc))
                    .is_ok()
                {
                    covered += self.idf_of(term);
                }
            }
        }
        let doc_coverage = covered / q_weight;
        // Best-sentence coverage in the article text.
        let text = self.text(doc);
        let mut sentence_coverage = 0.0f64;
        for sentence in split_sentences(&text) {
            let s_terms = query_terms(sentence);
            let matched: f64 = q_terms
                .iter()
                .filter(|t| s_terms.contains(t))
                .map(|t| self.idf_of(t))
                .sum();
            sentence_coverage = sentence_coverage.max(matched / q_weight);
        }
        let mut signal = (0.5 * doc_coverage + 0.5 * sentence_coverage).clamp(0.0, 1.0);
        // Superlative contradiction: the question asks for the
        // "largest X" but the choice's article calls it the "second
        // largest X" -- that is evidence against, not for.
        const SUPERLATIVES: &[&str] = &[
            "largest", "biggest", "smallest", "tallest", "longest", "shortest", "oldest",
            "youngest", "highest", "lowest", "fastest", "slowest", "heaviest", "lightest", "first",
            "greatest", "deepest", "widest",
        ];
        if let Some(sup) = q_terms.iter().find(|t| SUPERLATIVES.contains(&t.as_str())) {
            let lowered = text.to_ascii_lowercase();
            for ordinal in ["second", "third", "fourth", "fifth"] {
                if lowered.contains(&format!("{ordinal} {sup}"))
                    || lowered.contains(&format!("{ordinal}-{sup}"))
                {
                    signal *= 0.5;
                    break;
                }
            }
        }
        signal
    }

    fn idf_of(&self, term: &str) -> f64 {
        match self.term_entry(term) {
            Some(e) => e.idf as f64,
            // Unknown terms are treated as maximally specific: their
            // absence from the retrieved context is real (if weak)
            // evidence against the choice.
            None => 6.0,
        }
    }

    /// Conservative extractive fact answer: the best sentence from the
    /// top retrieved documents, only when it covers most of the
    /// question's content terms. Returns None rather than guessing --
    /// callers should treat Some(..) as a grounded candidate answer /
    /// supporting evidence, not as certainty.
    pub fn fact_answer(&self, question: &str) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let q_terms = query_terms(question);
        if q_terms.is_empty() {
            return None;
        }
        let docs = self.search_terms(&q_terms, 10);
        if docs.is_empty() {
            return None;
        }
        let top = docs[0].1;
        if top <= 0.0 {
            return None;
        }
        let q_weight: f64 = q_terms.iter().map(|t| self.idf_of(t)).sum();
        if q_weight <= 0.0 {
            return None;
        }

        let mut best: Option<(f64, String)> = None;
        for (doc, score) in &docs {
            let ratio = score / top;
            let doc_weight = 0.55 + 0.45 * ratio * ratio;
            let text = self.text(*doc);
            // Definition shortcut: the top document IS the thing asked
            // about (its title terms all appear in the question), so
            // its first sentence is a grounded definition.
            let title_terms = query_terms(self.title(*doc));
            let title_match =
                !title_terms.is_empty() && title_terms.iter().all(|t| q_terms.contains(t));
            for (i, sentence) in split_sentences(&text).into_iter().enumerate() {
                let s = sentence.trim();
                if s.len() < 25 || s.len() > 340 || s.contains("may refer to") {
                    continue;
                }
                // Reject link-list / navigation fragments that leak into
                // article text: no sentence-final punctuation, section
                // markers, or mostly-capitalised word salad.
                if !s.ends_with(['.', '!', '?'])
                    || s.contains("Other websites")
                    || s.contains("External links")
                    || s.contains("See also")
                {
                    continue;
                }
                let words: Vec<&str> = s.split_whitespace().collect();
                let capitalised = words
                    .iter()
                    .filter(|w| w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                    .count();
                if words.len() >= 6 && capitalised * 5 > words.len() * 3 {
                    continue;
                }
                let s_terms = query_terms(s);
                let matched: Vec<&String> =
                    q_terms.iter().filter(|t| s_terms.contains(t)).collect();
                if matched.is_empty() {
                    continue;
                }
                let coverage: f64 = matched.iter().map(|t| self.idf_of(t)).sum::<f64>() / q_weight;
                let definition = title_match && i == 0 && coverage >= 0.35;
                if !definition && (coverage < 0.55 || matched.len() < 2.min(q_terms.len())) {
                    continue;
                }
                let mut value = coverage * doc_weight + 0.10 / (1.0 + i as f64);
                if title_match {
                    value *= 1.15;
                }
                if definition {
                    value += 0.03;
                }
                if best.as_ref().map(|(b, _)| value > *b).unwrap_or(true) {
                    best = Some((value, s.to_string()));
                }
            }
        }
        best.map(|(_, s)| s)
    }

    /// Estimated resident bytes of the in-memory index (excludes the
    /// on-disk article text / OS page cache for file-backed corpora).
    pub fn resident_bytes(&self) -> usize {
        let vocab: usize = self
            .terms
            .iter()
            .map(|e| std::mem::size_of::<TermEntry>() + e.term.len())
            .sum();
        let texts = match &self.texts {
            TextStore::Memory { blob, offsets } => blob.len() + offsets.len() * 4,
            TextStore::File { offsets, lens, .. } => offsets.len() * 8 + lens.len() * 4,
        };
        vocab
            + self.postings.len() * 4
            + self.doc_len.len() * 2
            + self.doc_denom.len() * 4
            + self.title_blob.len()
            + self.title_offsets.len() * 4
            + texts
    }
}

fn normalised_phrase(text: &str) -> String {
    let mut lowered = text.to_string();
    lowered.make_ascii_lowercase();
    let mut out = String::with_capacity(lowered.len());
    let mut last_space = true;
    for c in lowered.chars() {
        if c.is_alphanumeric() {
            out.push(c);
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim_end().to_string()
}

fn is_negated_question(question: &str) -> bool {
    let lowered = question.to_ascii_lowercase();
    [
        " not ",
        "n't ",
        " except",
        " never ",
        " false",
        " incorrect",
    ]
    .iter()
    .any(|p| lowered.contains(p))
        || lowered.starts_with("which of the following is not")
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'.' | b'!' | b'?') && (i + 1 == bytes.len() || bytes[i + 1] == b' ')
        {
            // Avoid splitting decimals/abbreviations like "e.g. x":
            // require the next non-space char to look like a new
            // sentence (uppercase/digit) or end of text.
            let next = text[i + 1..].trim_start().chars().next();
            if next
                .map(|c| c.is_uppercase() || c.is_ascii_digit())
                .unwrap_or(true)
            {
                out.push(&text[start..=i]);
                start = i + 1;
            }
        }
        i += 1;
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

fn make_snippet(text: &str, terms: &[String]) -> String {
    const WINDOW_BEFORE: usize = 80;
    const WINDOW_AFTER: usize = 200;
    let mut lowered = text.to_string();
    lowered.make_ascii_lowercase();
    let mut hit: Option<usize> = None;
    for term in terms {
        if let Some(pos) = lowered.find(term.as_str()) {
            hit = Some(match hit {
                Some(h) => h.min(pos),
                None => pos,
            });
        }
    }
    let (mut start, mut end) = match hit {
        Some(pos) => (
            pos.saturating_sub(WINDOW_BEFORE),
            (pos + WINDOW_AFTER).min(text.len()),
        ),
        None => (0, text.len().min(WINDOW_BEFORE + WINDOW_AFTER)),
    };
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    // Snap to word boundaries where possible.
    if start > 0 {
        if let Some(sp) = text[start..].find(' ') {
            if sp < 24 {
                start += sp + 1;
            }
        }
    }
    if end < text.len() {
        if let Some(sp) = text[..end].rfind(' ') {
            if end - sp < 24 {
                end = sp;
            }
        }
    }
    let mut snippet = String::new();
    if start > 0 {
        snippet.push_str("... ");
    }
    snippet.push_str(text[start..end].trim());
    if end < text.len() {
        snippet.push_str(" ...");
    }
    snippet
}

// ---------------------------------------------------------------------
// Binary sidecar cache (`<index>.kbin`)
//
// Layout (all little-endian): magic "KEIMKBIN", u32 version=1,
// u64 source TSV length, i64 source mtime secs, u32 mtime nanos,
// f32 avgdl bits, u32 n_docs, u32 n_terms, u64 n_postings,
// u16 doc_len[n_docs], u32 title_offsets[n_docs+1],
// u64 title_blob_len + bytes, u64 text_offsets[n_docs],
// u32 text_lens[n_docs], per term: u32 term_len + bytes +
// u32 start + u32 len + f32 idf bits, u32 postings[n_postings],
// u64 checksum (Fx-style chunk hash of all preceding bytes).
// Every length/offset is bounds-checked on load; any mismatch,
// truncation or checksum failure discards the cache and the caller
// re-parses the TSV. The cache is a pure load-time optimisation.
// ---------------------------------------------------------------------

fn cache_enabled() -> bool {
    !matches!(
        std::env::var("KEIM_CORPUS_CACHE").as_deref(),
        Ok("off") | Ok("0") | Ok("false")
    )
}

fn cache_path(index_path: &std::path::Path) -> PathBuf {
    if let Ok(explicit) = std::env::var("KEIM_CORPUS_CACHE_PATH") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
        }
    }
    let mut os = index_path.as_os_str().to_owned();
    os.push(".kbin");
    PathBuf::from(os)
}

/// (len, mtime_secs, mtime_nanos) fingerprint of the source TSV.
fn source_fingerprint(path: &std::path::Path) -> Option<(u64, i64, u32)> {
    let md = std::fs::metadata(path).ok()?;
    let mtime = md.modified().ok()?;
    let (secs, nanos) = match mtime.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
        Err(e) => {
            let d = e.duration();
            (-(d.as_secs() as i64), d.subsec_nanos())
        }
    };
    Some((md.len(), secs, nanos))
}

fn cache_checksum(bytes: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    h.write(bytes);
    h.finish() ^ (bytes.len() as u64).wrapping_mul(FX_SEED)
}

fn save_binary_cache(index_path: &std::path::Path, corpus: &Corpus) {
    // Only file-backed corpora are cacheable (offsets refer to the TSV).
    let TextStore::File { offsets, lens, .. } = &corpus.texts else {
        return;
    };
    let Some((src_len, secs, nanos)) = source_fingerprint(index_path) else {
        return;
    };
    let mut out: Vec<u8> = Vec::with_capacity(corpus.resident_bytes() + 4096);
    out.extend_from_slice(b"KEIMKBIN");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&src_len.to_le_bytes());
    out.extend_from_slice(&secs.to_le_bytes());
    out.extend_from_slice(&nanos.to_le_bytes());
    out.extend_from_slice(&corpus.avgdl.to_bits().to_le_bytes());
    out.extend_from_slice(&(corpus.doc_len.len() as u32).to_le_bytes());
    out.extend_from_slice(&(corpus.terms.len() as u32).to_le_bytes());
    out.extend_from_slice(&(corpus.postings.len() as u64).to_le_bytes());
    for &v in &corpus.doc_len {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &corpus.title_offsets {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(corpus.title_blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&corpus.title_blob);
    for &v in offsets {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in lens {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for e in &corpus.terms {
        out.extend_from_slice(&(e.term.len() as u32).to_le_bytes());
        out.extend_from_slice(e.term.as_bytes());
        out.extend_from_slice(&e.start.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
        out.extend_from_slice(&e.idf.to_bits().to_le_bytes());
    }
    for &v in &corpus.postings {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let sum = cache_checksum(&out);
    out.extend_from_slice(&sum.to_le_bytes());

    // Atomic publish: unique tmp file in the same directory + rename,
    // so concurrent first-loaders never see a torn cache. Best
    // effort: a read-only index directory simply skips caching.
    let dest = cache_path(index_path);
    let mut tmp_os = dest.as_os_str().to_owned();
    tmp_os.push(format!(".tmp{}", std::process::id()));
    let tmp = PathBuf::from(tmp_os);
    if std::fs::write(&tmp, &out).is_ok() {
        if std::fs::rename(&tmp, &dest).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

struct CacheReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> CacheReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }
    fn u16_vec(&mut self, n: usize) -> Option<Vec<u16>> {
        let raw = self.take(n.checked_mul(2)?)?;
        Some(
            raw.chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }
    fn u32_vec(&mut self, n: usize) -> Option<Vec<u32>> {
        let raw = self.take(n.checked_mul(4)?)?;
        Some(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }
    fn u64_vec(&mut self, n: usize) -> Option<Vec<u64>> {
        let raw = self.take(n.checked_mul(8)?)?;
        Some(
            raw.chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }
}

fn load_binary_cache(index_path: &std::path::Path) -> Option<Corpus> {
    let (src_len, secs, nanos) = source_fingerprint(index_path)?;
    let bytes = std::fs::read(cache_path(index_path)).ok()?;
    if bytes.len() < 8 {
        return None;
    }
    let (body, sum_bytes) = bytes.split_at(bytes.len() - 8);
    let stored = u64::from_le_bytes(sum_bytes.try_into().ok()?);
    if cache_checksum(body) != stored {
        return None;
    }
    let mut r = CacheReader {
        bytes: body,
        pos: 0,
    };
    if r.take(8)? != b"KEIMKBIN" || r.u32()? != 1 {
        return None;
    }
    if r.u64()? != src_len || r.i64()? != secs || r.u32()? != nanos {
        return None; // stale: TSV changed since the cache was written
    }
    let avgdl = r.f32()?;
    if !avgdl.is_finite() || avgdl < 0.0 {
        return None;
    }
    let n_docs = r.u32()? as usize;
    let n_terms = r.u32()? as usize;
    let n_postings = r.u64()? as usize;
    if n_docs == 0 || n_docs > MAX_DOCS || n_terms > 8_000_000 {
        return None;
    }
    let doc_len = r.u16_vec(n_docs)?;
    let title_offsets = r.u32_vec(n_docs + 1)?;
    let title_blob_len = r.u64()? as usize;
    let title_blob = r.take(title_blob_len)?.to_vec();
    // Title offsets must be monotonic and inside the blob.
    if title_offsets.first() != Some(&0)
        || title_offsets.last().map(|&v| v as usize) != Some(title_blob_len)
        || title_offsets.windows(2).any(|w| w[0] > w[1])
    {
        return None;
    }
    let offsets = r.u64_vec(n_docs)?;
    let lens = r.u32_vec(n_docs)?;
    // Every text range must lie inside the source TSV.
    if offsets.iter().zip(&lens).any(|(&off, &len)| {
        off.checked_add(len as u64)
            .map_or(true, |end| end > src_len)
    }) {
        return None;
    }
    let mut terms: Vec<TermEntry> = Vec::with_capacity(n_terms);
    for _ in 0..n_terms {
        let term_len = r.u32()? as usize;
        if term_len == 0 || term_len > 256 {
            return None;
        }
        let term = std::str::from_utf8(r.take(term_len)?).ok()?.to_string();
        // Terms are stored strictly sorted (binary-search invariant).
        if terms
            .last()
            .map_or(false, |e: &TermEntry| e.term.as_ref() >= term.as_str())
        {
            return None;
        }
        let start = r.u32()?;
        let len = r.u32()?;
        let idf = r.f32()?;
        if !idf.is_finite() || (start as u64 + len as u64) > n_postings as u64 {
            return None;
        }
        terms.push(TermEntry {
            term: term.into_boxed_str(),
            start,
            len,
            idf,
        });
    }
    let postings = r.u32_vec(n_postings)?;
    if r.pos != body.len() {
        return None; // trailing bytes: not a cache we wrote
    }
    // Posting doc ids must be in range (search indexes doc arrays).
    if postings
        .iter()
        .any(|&packed| (packed >> 4) as usize >= n_docs)
    {
        return None;
    }
    let doc_denom = doc_denoms(&doc_len, avgdl);
    Some(Corpus {
        terms,
        postings,
        doc_len,
        doc_denom,
        avgdl,
        title_blob,
        title_offsets,
        texts: TextStore::File {
            path: index_path.to_path_buf(),
            #[cfg(unix)]
            file: File::open(index_path).ok()?,
            offsets,
            lens,
        },
    })
}

// ---------------------------------------------------------------------
// Global lazily-loaded corpus
// ---------------------------------------------------------------------

static GLOBAL: OnceLock<Option<Corpus>> = OnceLock::new();

fn index_candidates() -> Vec<PathBuf> {
    if let Ok(explicit) = std::env::var("KEIM_CORPUS_INDEX") {
        if !explicit.trim().is_empty() {
            return vec![PathBuf::from(explicit)];
        }
    }
    let mut out = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        out.push(
            PathBuf::from(home)
                .join("workspace")
                .join("pseudo-corpus")
                .join("simplewiki.index.tsv"),
        );
    }
    out.push(PathBuf::from("pseudo-corpus").join("simplewiki.index.tsv"));
    out
}

fn global() -> Option<&'static Corpus> {
    GLOBAL
        .get_or_init(|| {
            for path in index_candidates() {
                if path.is_file() {
                    if let Some(corpus) = Corpus::load(&path) {
                        return Some(corpus);
                    }
                }
            }
            None
        })
        .as_ref()
}

/// True when a corpus index was found and loaded. The first call (of
/// any entry point) performs the load; later calls are free.
pub fn available() -> bool {
    global().map(|c| !c.is_empty()).unwrap_or(false)
}

/// Number of indexed documents (0 when unavailable).
pub fn doc_count() -> usize {
    global().map(|c| c.doc_count()).unwrap_or(0)
}

/// Top documents for `query`: (title, snippet, BM25 score).
/// Empty when the corpus is unavailable.
pub fn search(query: &str, limit: usize) -> Vec<(String, String, f64)> {
    match global() {
        Some(c) => c.search(query, limit),
        None => Vec::new(),
    }
}

/// Retrieval support for a multiple-choice option, in [-1, 3];
/// 0.0 when unavailable or when there is no signal. See
/// `Corpus::mc_bonus` for semantics (including negation handling).
pub fn mc_bonus(question: &str, choice: &str) -> f64 {
    match global() {
        Some(c) => c.mc_bonus(question, choice),
        None => 0.0,
    }
}

/// Batch `mc_bonus` for all choices of one question (question
/// retrieval computed once; identical results to per-choice calls).
pub fn mc_bonuses(question: &str, choices: &[&str]) -> Vec<f64> {
    match global() {
        Some(c) => c.mc_bonuses(question, choices),
        None => vec![0.0; choices.len()],
    }
}

/// Warm the corpus now (load + index / binary-cache deserialize) so
/// the cost lands at startup, not on the first question. Returns
/// availability. Idempotent; later calls are free.
pub fn warm() -> bool {
    available()
}

/// Conservative extractive fact answer, or None. See
/// `Corpus::fact_answer`.
pub fn fact_answer(question: &str) -> Option<String> {
    global().and_then(|c| c.fact_answer(question))
}

/// Estimated resident bytes of the in-memory index (0 when
/// unavailable). Triggers the lazy load like the other entry points.
pub fn resident_bytes() -> usize {
    global().map(|c| c.resident_bytes()).unwrap_or(0)
}

// ---------------------------------------------------------------------
// Tests: synthetic in-memory index only -- no file or env dependence.
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic() -> Corpus {
        Corpus::from_documents(vec![
            (
                "France".into(),
                "France is a country in Western Europe. Paris is the capital city of France. \
                 The country is known for the Eiffel Tower, which stands in Paris. French is \
                 the official language of France."
                    .into(),
            ),
            (
                "Paris".into(),
                "Paris is the capital and largest city of France. The river Seine flows \
                 through Paris. Millions of tourists visit Paris every year to see its museums."
                    .into(),
            ),
            (
                "Mars".into(),
                "Mars is the fourth planet from the Sun. It is often called the Red Planet \
                 because iron oxide gives its surface a reddish colour. Two small moons, \
                 Phobos and Deimos, orbit Mars."
                    .into(),
            ),
            (
                "Venus".into(),
                "Venus is the second planet from the Sun. It is the hottest planet because \
                 its thick atmosphere traps heat. Venus rotates slowly in the opposite direction."
                    .into(),
            ),
            (
                "Photosynthesis".into(),
                "Photosynthesis is the process by which green plants make food using sunlight, \
                 water and carbon dioxide. Oxygen is released as a by-product of photosynthesis \
                 in plant leaves."
                    .into(),
            ),
            (
                "Ocean".into(),
                "An ocean is a very large area of salt water. The Pacific Ocean is the largest \
                 ocean on Earth. Oceans cover most of the surface of the Earth and contain \
                 many kinds of fish and other sea animals."
                    .into(),
            ),
            (
                "Dog".into(),
                "The dog is a domestic animal kept as a pet. Dogs were bred from wolves long \
                 ago. A dog can run fast and has a strong sense of smell."
                    .into(),
            ),
            (
                "City".into(),
                "A city is a large town where many people live and work. Cities have tall \
                 buildings, busy streets and public transport. The history of cities goes \
                 back thousands of years."
                    .into(),
            ),
            (
                "Water".into(),
                "Water is a clear liquid that falls as rain. Rivers and lakes are made of \
                 fresh water. People and animals need water to live, and plants use water \
                 to grow."
                    .into(),
            ),
            (
                "Sun".into(),
                "The Sun is the star at the centre of the Solar System. Earth and the other \
                 planets orbit the Sun. Sunlight gives energy to plants and warms the Earth."
                    .into(),
            ),
        ])
    }

    #[test]
    fn bm25_ranks_relevant_doc_first() {
        let c = synthetic();
        let hits = c.search("capital city of France", 3);
        assert!(!hits.is_empty());
        assert!(
            hits[0].0 == "France" || hits[0].0 == "Paris",
            "top hit was {}",
            hits[0].0
        );
        assert!(hits[0].2 > 0.0);
        // Snippet should show the matching context.
        assert!(hits[0].1.to_ascii_lowercase().contains("capital"));

        let hits = c.search("red planet iron oxide", 3);
        assert_eq!(hits[0].0, "Mars");

        // Entity lookup: the article itself must win its own name.
        assert_eq!(c.search("Mars", 1)[0].0, "Mars");
        assert_eq!(c.search("Paris", 1)[0].0, "Paris");
    }

    #[test]
    fn stemming_matches_inflections() {
        let c = synthetic();
        // "cities" in the City doc, "histories" nowhere; query forms
        // must still match via the shared stemmer.
        let hits = c.search("histories of cities", 3);
        assert_eq!(hits[0].0, "City");
        let hits = c.search("dogs running", 3);
        assert_eq!(hits[0].0, "Dog");
    }

    #[test]
    fn mc_bonus_favours_supported_choice() {
        let c = synthetic();
        let q = "What is the capital city of France?";
        let paris = c.mc_bonus(q, "Paris");
        let mars = c.mc_bonus(q, "Mars");
        let ocean = c.mc_bonus(q, "Pacific Ocean");
        assert!(paris > 0.5, "paris bonus {paris}");
        assert!(paris > mars + 0.5, "paris {paris} vs mars {mars}");
        assert!(paris > ocean, "paris {paris} vs ocean {ocean}");
        for b in [paris, mars, ocean] {
            assert!((-1.0..=3.0).contains(&b), "bonus out of bounds: {b}");
        }

        let q2 = "Which planet is known as the Red Planet?";
        assert!(c.mc_bonus(q2, "Mars") > c.mc_bonus(q2, "Venus"));
    }

    #[test]
    fn mc_bonus_no_signal_is_zero() {
        let c = synthetic();
        // Choice with no content terms of its own.
        assert_eq!(
            c.mc_bonus("What is the capital of France?", "All of the above"),
            0.0
        );
        // Choice that only repeats the question.
        assert_eq!(c.mc_bonus("What is the capital of France?", "France"), 0.0);
        // Question that retrieves nothing.
        assert_eq!(c.mc_bonus("Zqxjkvb wobblefrump snizzle?", "Paris"), 0.0);
    }

    #[test]
    fn mc_bonus_negation_flips() {
        let c = synthetic();
        let q = "Which of the following is NOT a planet that orbits the Sun?";
        // Mars/Venus are supported by the retrieved context, so under
        // negation they should be penalised relative to an unsupported
        // choice.
        assert!(c.mc_bonus(q, "Dog") > c.mc_bonus(q, "Mars"));
    }

    #[test]
    fn fact_answer_extracts_grounded_sentence() {
        let c = synthetic();
        let ans = c
            .fact_answer("What is the capital city of France?")
            .expect("grounded fact");
        assert!(ans.contains("Paris"), "fact was: {ans}");
        assert!(ans.contains("capital"), "fact was: {ans}");

        // No coverage in the corpus -> None, not a guess.
        assert!(c
            .fact_answer("What is the airspeed velocity of an unladen swallow?")
            .is_none());
    }

    #[test]
    fn unavailable_corpus_is_all_zero() {
        let c = Corpus::empty();
        assert!(c.is_empty());
        assert_eq!(c.doc_count(), 0);
        assert!(c.search("capital of France", 5).is_empty());
        assert_eq!(c.mc_bonus("What is the capital of France?", "Paris"), 0.0);
        assert!(c.fact_answer("What is the capital of France?").is_none());
    }

    #[test]
    fn tsv_round_trip_with_escapes() {
        let tsv = "Alpha\\tBeta\tFirst line\\nsecond line about alpha particles and beta decay.\n\
                   Gamma\tGamma rays are high energy light from radioactive decay.\n\
                   malformed line without tab\n";
        let c = Corpus::from_tsv_str(tsv);
        assert_eq!(c.doc_count(), 2);
        let hits = c.search("alpha particles beta decay", 2);
        assert_eq!(hits[0].0, "Alpha\tBeta");
        assert!(c.resident_bytes() > 0);
    }

    #[test]
    fn stopwords_are_sorted_for_binary_search() {
        let mut sorted = STOPWORDS.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, STOPWORDS);
    }

    #[test]
    fn bounded_line_reader_caps_storage_before_allocating_line() {
        // A line far over cap is drained without ever storing it:
        // the buffer stays at cap, total/over_cap are exact, and
        // the following line reads cleanly.
        let mut data = vec![b'x'; MAX_LINE_BYTES * 4];
        data.push(b'\n');
        data.extend_from_slice(b"next\n");
        let mut reader = std::io::BufReader::with_capacity(1024, &data[..]);
        let mut buf: Vec<u8> = Vec::new();
        let (total, over) = read_bounded_line(&mut reader, &mut buf, MAX_LINE_BYTES)
            .unwrap()
            .unwrap();
        assert_eq!(total, MAX_LINE_BYTES * 4 + 1);
        assert!(over);
        assert_eq!(buf.len(), MAX_LINE_BYTES);
        let (total, over) = read_bounded_line(&mut reader, &mut buf, MAX_LINE_BYTES)
            .unwrap()
            .unwrap();
        assert_eq!((total, over), (5, false));
        assert_eq!(buf, b"next\n");
        assert!(read_bounded_line(&mut reader, &mut buf, MAX_LINE_BYTES)
            .unwrap()
            .is_none());
        // No trailing newline at EOF still yields the final line.
        let mut reader = std::io::BufReader::new(&b"tail"[..]);
        let (total, over) = read_bounded_line(&mut reader, &mut buf, MAX_LINE_BYTES)
            .unwrap()
            .unwrap();
        assert_eq!((total, over), (4, false));
    }

    #[test]
    fn oversize_lines_are_skipped_by_tsv_and_file_loaders() {
        let big = "x".repeat(MAX_LINE_BYTES + 1);
        let tsv = format!("Alpha\tAlpha particles and beta decay.\nBig\t{big}\nGamma\tGamma rays are high energy light.\n");
        let c = Corpus::from_tsv_str(&tsv);
        assert_eq!(c.doc_count(), 2);

        let path =
            std::env::temp_dir().join(format!("keim-corpus-oversize-{}.tsv", std::process::id()));
        std::fs::write(&path, &tsv).unwrap();
        let loaded = Corpus::load(&path).expect("valid docs around oversize line load");
        assert_eq!(loaded.doc_count(), 2);
        let hits = loaded.search("gamma rays high energy", 2);
        assert_eq!(hits[0].0, "Gamma");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(cache_path(&path));
    }

    #[test]
    fn binary_cache_roundtrip_identical_and_corruption_falls_back() {
        let dir = std::env::temp_dir().join(format!("keim-corpus-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("index.tsv");
        let tsv = "France\tFrance is a country in Western Europe. Paris is the capital city of France.\nMars\tMars is the fourth planet from the Sun. It is often called the Red Planet.\nVenus\tVenus is the second planet from the Sun and the hottest planet.\n";
        std::fs::write(&path, tsv).unwrap();
        let q = "Which planet is known as the Red Planet?";
        let choices = ["Mars", "Venus", "France"];
        // First load parses TSV and writes the sidecar.
        let first = Corpus::load(&path).expect("tsv load");
        assert!(cache_path(&path).is_file(), "sidecar written");
        let want: Vec<f64> = choices.iter().map(|c| first.mc_bonus(q, c)).collect();
        let want_search = first.search("capital city of France", 2);
        // Second load comes from the binary cache: identical results.
        let second = Corpus::load(&path).expect("cache load");
        let got: Vec<f64> = choices.iter().map(|c| second.mc_bonus(q, c)).collect();
        assert_eq!(want, got);
        assert_eq!(want_search, second.search("capital city of France", 2));
        assert_eq!(
            second.fact_answer("What is the capital city of France?"),
            first.fact_answer("What is the capital city of France?")
        );
        // Batch bonuses identical to per-choice calls.
        assert_eq!(second.mc_bonuses(q, &choices), want);
        // Corrupt cache: checksum mismatch -> TSV fallback, same answer.
        std::fs::write(cache_path(&path), b"KEIMKBIN garbage").unwrap();
        let third = Corpus::load(&path).expect("fallback load");
        assert_eq!(third.mc_bonuses(q, &choices), want);
        // Stale cache (TSV changed): fingerprint mismatch -> re-parse.
        std::fs::write(&path, format!("{tsv}Ocean\tThe Pacific Ocean is the largest ocean on Earth.\n")).unwrap();
        let fourth = Corpus::load(&path).expect("stale-cache load");
        assert_eq!(fourth.doc_count(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resident_bytes_scales_with_corpus() {
        let c = synthetic();
        assert!(c.resident_bytes() > 1_000);
        assert_eq!(c.doc_count(), 10);
    }
}
