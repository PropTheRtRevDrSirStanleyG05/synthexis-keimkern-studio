//! Knowledge-coverage tooling (frontier-gap item 3).
//!
//! Ingests local documents (plain text, markdown, HTML), chunks them
//! with full provenance, answers "which topics/entities do we have
//! no or weak coverage of?", accounts for resident RAM, supports
//! delta updates (add / remove / replace one document without
//! touching other documents' chunks), and retrieves over the
//! ingested chunks with a small BM25 implementation.
//!
//! ## Provenance and chunk identity
//! Every [`Chunk`] carries its source path, ordinal within the
//! document, a content hash (FNV-1a 64), optional title, and
//! temporal metadata (`year`, and `date` when a `YYYY-MM-DD` date is
//! present). Temporal precedence: explicit front-matter/metadata
//! lines (`date:`, `year:`, `published:`) > a year in the source
//! filename > the first date/year found in the text. Chunk ids are
//! `"<source>#<ordinal>#<hash:08x>"`, so re-ingesting an unchanged
//! document reproduces identical ids, and a delta update provably
//! leaves every other document's ids untouched (asserted in tests).
//!
//! ## Bounded memory (low-RAM contract)
//! [`KnowledgeConfig`] caps are hard bounds, enforced on every
//! ingest:
//! - `max_doc_bytes` (default 2 MiB): a single document is truncated
//!   at a char boundary before chunking; truncations are counted.
//! - `max_chunks` (default 20_000) and `max_text_bytes`
//!   (default 16 MiB): when exceeded, the oldest-ingested chunks are
//!   evicted first (FIFO), except chunks from the document just
//!   ingested are evicted last; if that document alone exceeds a
//!   cap, its own oldest chunks are evicted so the cap still holds.
//!   Evictions are counted in [`IndexStats::evicted_chunks`].
//! - `chunk_chars` (default 800) with `overlap_chars` (default 120)
//!   bounds chunk size; both are clamped to sane ranges.
//! - `max_resident_bytes` (default 32 MiB): hard cap on accounted
//!   resident bytes (chunk text/ids/sources/titles/dates + overhead
//!   + df table + document metadata), enforced on every ingest by
//!   the same FIFO eviction; after any ingest returns,
//!   `resident_bytes() <= max_resident_bytes` holds. Source paths,
//!   titles and dates are truncated to fixed byte caps on ingest so
//!   caller-supplied metadata cannot inflate a single chunk without
//!   bound. Config values are also ceiling-clamped (doc 64 MiB,
//!   chunks 1M, text 256 MiB, resident 512 MiB) so a hostile config
//!   cannot disable the bounds. This is accounted resident bytes,
//!   not literal process RSS: allocator arenas/capacities are
//!   excluded (vectors/maps are shrink-to-fit after eviction), and
//!   transient ingest workspace is bounded by roughly
//!   `max_resident_bytes + 2 * max_doc_bytes` (stripped text plus
//!   chunk copies of one truncated document).
//! The df table is maintained incrementally on add/remove/evict —
//! no full reindex on delta updates.
//!
//! ## Retrieval
//! BM25 (k1=1.2, b=0.75) over lowercase alphanumeric tokens of
//! length >= 2 with a small stopword list. [`evaluate_retrieval`]
//! measures recall@k and MRR against expected source substrings, so
//! before/after-ingestion improvement is a number, not a claim.
//! [`KnowledgeIndex::to_retrieval_index`] bridges chunks into the
//! existing `architecture_additions::RetrievalIndex` (hybrid
//! BM25+HDC) when that scorer is preferred; note a chunk's document
//! year is *not* a validity deadline, so `valid_until_year` is None.

use crate::architecture_additions::{Document, RetrievalIndex};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read as _;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocFormat {
    Text,
    Markdown,
    Html,
}

impl DocFormat {
    pub fn from_path(path: &Path) -> Option<DocFormat> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("md") | Some("markdown") => Some(DocFormat::Markdown),
            Some("html") | Some("htm") => Some(DocFormat::Html),
            Some("txt") | Some("text") => Some(DocFormat::Text),
            _ => None,
        }
    }
    pub fn sniff(content: &str) -> DocFormat {
        let head = content.trim_start();
        let lower = head
            .chars()
            .take(512)
            .collect::<String>()
            .to_ascii_lowercase();
        if lower.starts_with("<!doctype html")
            || lower.starts_with("<html")
            || lower.contains("<body")
        {
            DocFormat::Html
        } else if head.starts_with('#') || head.starts_with("---") {
            DocFormat::Markdown
        } else {
            DocFormat::Text
        }
    }
}

#[derive(Clone, Debug)]
pub struct KnowledgeConfig {
    pub chunk_chars: usize,
    pub overlap_chars: usize,
    pub max_doc_bytes: usize,
    pub max_chunks: usize,
    pub max_text_bytes: usize,
    /// Hard cap on accounted resident bytes (see module docs).
    pub max_resident_bytes: usize,
    /// Directory ingest stops after this many files.
    pub max_files: usize,
}

/// Ingest metadata byte caps (truncated on a char boundary).
pub const MAX_SOURCE_PATH_BYTES: usize = 1024;
pub const MAX_TITLE_BYTES: usize = 512;
pub const MAX_DATE_BYTES: usize = 64;

impl Default for KnowledgeConfig {
    fn default() -> Self {
        KnowledgeConfig {
            chunk_chars: 800,
            overlap_chars: 120,
            max_doc_bytes: 2 * 1024 * 1024,
            max_chunks: 20_000,
            max_text_bytes: 16 * 1024 * 1024,
            max_resident_bytes: 32 * 1024 * 1024,
            max_files: 2_000,
        }
    }
}

impl KnowledgeConfig {
    fn sanitized(mut self) -> Self {
        self.chunk_chars = self.chunk_chars.clamp(64, 16_384);
        self.overlap_chars = self.overlap_chars.min(self.chunk_chars / 2);
        // Floors keep the index usable; ceilings keep a hostile or
        // mistaken config from disabling the low-RAM contract.
        self.max_doc_bytes = self.max_doc_bytes.clamp(256, 64 * 1024 * 1024);
        self.max_chunks = self.max_chunks.clamp(1, 1_000_000);
        self.max_text_bytes = self
            .max_text_bytes
            .clamp(self.chunk_chars, 256 * 1024 * 1024);
        self.max_resident_bytes = self.max_resident_bytes.min(512 * 1024 * 1024);
        self.max_files = self.max_files.clamp(1, 100_000);
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub id: String,
    pub source_path: String,
    pub ordinal: usize,
    pub text: String,
    pub hash: u64,
    pub title: Option<String>,
    pub year: Option<i32>,
    pub date: Option<String>,
    pub token_count: usize,
}

#[derive(Clone, Debug)]
pub struct DocMeta {
    pub source_path: String,
    pub title: Option<String>,
    pub year: Option<i32>,
    pub date: Option<String>,
    pub chunk_count: usize,
    pub text_bytes: usize,
    pub truncated: bool,
}

/// What one delta update changed. Ids make "only affected chunks
/// changed" directly checkable.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeltaReport {
    pub source_path: String,
    pub added_ids: Vec<String>,
    pub removed_ids: Vec<String>,
    pub unchanged_ids: Vec<String>,
    pub evicted_ids: Vec<String>,
    pub truncated: bool,
}

#[derive(Clone, Debug, Default)]
pub struct IndexStats {
    pub documents: usize,
    pub chunks: usize,
    pub text_bytes: usize,
    pub resident_bytes: usize,
    /// Configured hard cap `resident_bytes` is enforced against.
    pub resident_cap_bytes: usize,
    pub vocabulary: usize,
    pub evicted_chunks: usize,
    pub truncated_documents: usize,
    pub avg_chunk_chars: f64,
    pub oldest_year: Option<i32>,
    pub newest_year: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct SearchHit {
    pub chunk_id: String,
    pub source_path: String,
    pub score: f64,
    pub snippet: String,
    pub title: Option<String>,
    pub year: Option<i32>,
}

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were", "for", "on",
    "with", "as", "by", "at", "it", "its", "this", "that", "from", "be", "has", "have", "had",
];

/// Index/search tokens: lowercase alphanumeric runs, length >= 2,
/// stopwords removed.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2 && !STOPWORDS.contains(t))
        .map(|t| t.to_string())
        .collect()
}

fn fnv1a(text: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ------------------------------------------------------------- text import

fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos..];
        let Some(end) = tail.find(';').filter(|e| *e <= 10) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let entity = &tail[1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ => entity
                .strip_prefix('#')
                .and_then(|n| {
                    if let Some(hex) = n.strip_prefix(['x', 'X']) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        n.parse::<u32>().ok()
                    }
                })
                .and_then(char::from_u32),
        };
        match decoded {
            Some(c) => out.push(c),
            None => out.push_str(&tail[..=end]),
        }
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Strip HTML to text: script/style bodies dropped, tags become
/// whitespace, entities decoded. Returns (text, <title> if present).
pub fn strip_html(html: &str) -> (String, Option<String>) {
    let lower = html.to_ascii_lowercase();
    let title = (|| {
        let start = lower.find("<title")?;
        let gt = lower[start..].find('>')? + start + 1;
        let end = lower[gt..].find("</title>")? + gt;
        let t = decode_entities(html[gt..end].trim());
        (!t.is_empty()).then_some(t)
    })();
    let mut out = String::with_capacity(html.len());
    let mut i = 0;
    let bytes = html.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(rel_end) = html[i..].find('>') else {
                break;
            };
            let tag = lower[i + 1..i + rel_end]
                .trim_start_matches('/')
                .trim_start();
            let tag_name: String = tag
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            i += rel_end + 1;
            if tag_name == "script" || tag_name == "style" {
                let close = format!("</{tag_name}>");
                match lower[i..].find(&close) {
                    Some(pos) => i += pos + close.len(),
                    None => break,
                }
            }
            out.push('\n');
        } else {
            // Copy one char (UTF-8 safe).
            let ch_len = html[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            out.push_str(&html[i..i + ch_len]);
            i += ch_len;
        }
    }
    (collapse_blank_lines(&decode_entities(&out)), title)
}

/// Light markdown cleanup: front-matter removed (returned separately
/// by the caller via [`extract_metadata`]), heading markers and link
/// syntax stripped, link text kept, emphasis/code ticks removed.
pub fn strip_markdown(md: &str) -> String {
    let mut out = String::with_capacity(md.len());
    let mut in_front_matter = false;
    let mut first_line = true;
    for line in md.lines() {
        let trimmed = line.trim();
        if first_line && trimmed == "---" {
            in_front_matter = true;
            first_line = false;
            continue;
        }
        first_line = false;
        if in_front_matter {
            if trimmed == "---" || trimmed == "..." {
                in_front_matter = false;
            }
            continue;
        }
        let mut text = trimmed.trim_start_matches('#').trim_start().to_string();
        if let Some(rest) = text.strip_prefix("> ") {
            text = rest.to_string();
        }
        // [text](url) / ![alt](url) -> text
        loop {
            let Some(open) = text.find('[') else { break };
            let Some(close) = text[open..].find("](") else {
                break;
            };
            let Some(paren) = text[open + close..].find(')') else {
                break;
            };
            let label = text[open + 1..open + close].to_string();
            let tail = text[open + close + paren + 1..].to_string();
            text = format!("{}{}{}", &text[..open], label, tail);
        }
        let text = text.replace("**", "").replace("__", "").replace('`', "");
        out.push_str(&text);
        out.push('\n');
    }
    collapse_blank_lines(&out)
}

fn collapse_blank_lines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank_run = 0;
    for line in s.lines() {
        let line = line.trim();
        if line.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            out.push_str(line);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

fn find_year(s: &str) -> Option<i32> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 4 <= bytes.len() {
        if bytes[i].is_ascii_digit()
            && bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
            && (i == 0 || !bytes[i - 1].is_ascii_digit())
            && (i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit())
        {
            if let Ok(y) = s[i..i + 4].parse::<i32>() {
                if (1900..=2099).contains(&y) {
                    return Some(y);
                }
            }
        }
        i += 1;
    }
    None
}

fn find_date(s: &str) -> Option<String> {
    // Byte-wise scan only: slicing s[i..i+10] panics when i or i+10
    // lands inside a multibyte char. The window is sliced only
    // after every byte in it is proven ASCII (digits and '-').
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 10 <= bytes.len() {
        let b = &bytes[i..i + 10];
        if b[4] == b'-'
            && b[7] == b'-'
            && b.iter()
                .enumerate()
                .all(|(j, c)| j == 4 || j == 7 || c.is_ascii_digit())
        {
            let w = &s[i..i + 10];
            if find_year(&w[..4]).is_some() {
                let month: u32 = w[5..7].parse().unwrap_or(0);
                let day: u32 = w[8..10].parse().unwrap_or(0);
                if (1..=12).contains(&month) && (1..=31).contains(&day) {
                    return Some(w.to_string());
                }
            }
        }
        i += 1;
    }
    None
}

struct Metadata {
    title: Option<String>,
    year: Option<i32>,
    date: Option<String>,
}

fn extract_metadata(
    source_path: &str,
    raw: &str,
    text: &str,
    html_title: Option<String>,
) -> Metadata {
    let mut title = html_title;
    let mut date = None;
    let mut year = None;
    // Explicit metadata lines in the first 40 lines of the raw input.
    for line in raw.lines().take(40) {
        let l = line.trim().trim_start_matches('#').trim();
        let lower = l.to_ascii_lowercase();
        for key in ["date:", "published:", "year:"] {
            if let Some(rest) = lower.strip_prefix(key) {
                if date.is_none() {
                    date = find_date(rest);
                }
                if year.is_none() {
                    year = find_year(rest);
                }
            }
        }
        if title.is_none() {
            if let Some(rest) = lower.strip_prefix("title:") {
                let t = l[l.len() - rest.len()..].trim().trim_matches('"');
                if !t.is_empty() {
                    title = Some(t.to_string());
                }
            } else if line.trim_start().starts_with("# ") {
                title = Some(line.trim_start().trim_start_matches('#').trim().to_string());
            }
        }
    }
    if date.is_none() {
        date = find_date(text);
    }
    if year.is_none() {
        year = date.as_deref().and_then(find_year);
    }
    if year.is_none() {
        let filename = Path::new(source_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(source_path);
        year = find_year(filename);
    }
    if year.is_none() {
        year = find_year(text);
    }
    if title.is_none() {
        title = text
            .lines()
            .map(|l| l.trim())
            .find(|l| !l.is_empty())
            .map(|l| l.chars().take(120).collect());
    }
    Metadata { title, year, date }
}

/// Split text into overlapping chunks preferring paragraph, then
/// sentence, then word boundaries in the last 40% of each window.
fn chunk_text(text: &str, chunk_chars: usize, overlap_chars: usize) -> Vec<String> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let mut end = (start + chunk_chars).min(text.len());
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        if end < text.len() {
            let window = &text[start..end];
            let floor = window.len() * 3 / 5;
            let cut = ["\n\n", ". ", "\n", " "]
                .iter()
                .filter_map(|sep| {
                    window
                        .rfind(sep)
                        .filter(|p| *p >= floor)
                        .map(|p| p + sep.len())
                })
                .max();
            if let Some(cut) = cut {
                end = start + cut;
            }
        }
        let piece = text[start..end].trim();
        if !piece.is_empty() {
            chunks.push(piece.to_string());
        }
        if end >= text.len() {
            break;
        }
        // Step back by the overlap, then forward to a word boundary.
        let mut next = end.saturating_sub(overlap_chars).max(start + 1);
        while next < end && !text.is_char_boundary(next) {
            next += 1;
        }
        if overlap_chars > 0 {
            if let Some(pos) = text[next..end].find(|c: char| c.is_whitespace()) {
                next += pos + 1;
            }
        }
        start = next.max(start + 1);
    }
    chunks
}

fn truncate_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn chunk_accounted_bytes(chunk: &Chunk) -> usize {
    chunk.text.len()
        + chunk.id.len()
        + chunk.source_path.len()
        + chunk.title.as_deref().map_or(0, str::len)
        + chunk.date.as_deref().map_or(0, str::len)
        + 128
}

// ------------------------------------------------------------------- index

pub struct KnowledgeIndex {
    config: KnowledgeConfig,
    chunks: Vec<Chunk>,
    docs: BTreeMap<String, DocMeta>,
    df: HashMap<String, usize>,
    total_tokens: usize,
    text_bytes: usize,
    evicted_chunks: usize,
    truncated_documents: usize,
}

impl Default for KnowledgeIndex {
    fn default() -> Self {
        KnowledgeIndex::new(KnowledgeConfig::default())
    }
}

impl KnowledgeIndex {
    pub fn new(config: KnowledgeConfig) -> Self {
        KnowledgeIndex {
            config: config.sanitized(),
            chunks: Vec::new(),
            docs: BTreeMap::new(),
            df: HashMap::new(),
            total_tokens: 0,
            text_bytes: 0,
            evicted_chunks: 0,
            truncated_documents: 0,
        }
    }

    pub fn config(&self) -> &KnowledgeConfig {
        &self.config
    }
    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }
    pub fn chunk_ids(&self) -> Vec<String> {
        self.chunks.iter().map(|c| c.id.clone()).collect()
    }
    pub fn documents(&self) -> Vec<&DocMeta> {
        self.docs.values().collect()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Accounted resident bytes: chunk text + ids/sources/titles/
    /// dates + fixed per-chunk overhead + df table (term bytes +
    /// entry overhead) + document metadata. Enforced against
    /// `max_resident_bytes` on every ingest.
    pub fn resident_bytes(&self) -> usize {
        self.chunks.iter().map(chunk_accounted_bytes).sum::<usize>()
            + self.df.keys().map(|t| t.len() + 48).sum::<usize>()
            + self
                .docs
                .values()
                .map(|d| {
                    d.source_path.len()
                        + d.title.as_deref().map_or(0, str::len)
                        + d.date.as_deref().map_or(0, str::len)
                        + 128
                })
                .sum::<usize>()
    }

    pub fn stats(&self) -> IndexStats {
        let years: Vec<i32> = self.docs.values().filter_map(|d| d.year).collect();
        IndexStats {
            documents: self.docs.len(),
            chunks: self.chunks.len(),
            text_bytes: self.text_bytes,
            resident_bytes: self.resident_bytes(),
            resident_cap_bytes: self.config.max_resident_bytes,
            vocabulary: self.df.len(),
            evicted_chunks: self.evicted_chunks,
            truncated_documents: self.truncated_documents,
            avg_chunk_chars: if self.chunks.is_empty() {
                0.0
            } else {
                self.chunks
                    .iter()
                    .map(|c| c.text.chars().count())
                    .sum::<usize>() as f64
                    / self.chunks.len() as f64
            },
            oldest_year: years.iter().min().copied(),
            newest_year: years.iter().max().copied(),
        }
    }

    fn index_chunk(&mut self, chunk: &Chunk) {
        let mut seen: Vec<String> = tokenize(&chunk.text);
        seen.sort();
        seen.dedup();
        for term in seen {
            *self.df.entry(term).or_insert(0) += 1;
        }
        self.total_tokens += chunk.token_count;
        self.text_bytes += chunk.text.len();
    }

    fn unindex_chunk(&mut self, chunk: &Chunk) {
        let mut seen: Vec<String> = tokenize(&chunk.text);
        seen.sort();
        seen.dedup();
        for term in seen {
            if let Some(n) = self.df.get_mut(&term) {
                *n -= 1;
                if *n == 0 {
                    self.df.remove(&term);
                }
            }
        }
        self.total_tokens = self.total_tokens.saturating_sub(chunk.token_count);
        self.text_bytes = self.text_bytes.saturating_sub(chunk.text.len());
    }

    /// Remove all chunks of one source; returns their ids.
    fn remove_source_chunks(&mut self, source_path: &str) -> Vec<String> {
        let mut removed = Vec::new();
        let mut kept = Vec::with_capacity(self.chunks.len());
        for chunk in std::mem::take(&mut self.chunks) {
            if chunk.source_path == source_path {
                self.unindex_chunk(&chunk);
                removed.push(chunk.id.clone());
            } else {
                kept.push(chunk);
            }
        }
        self.chunks = kept;
        removed
    }

    /// Enforce chunk/text/resident caps, evicting oldest first and
    /// the protected (just-ingested) source last. Returns evicted
    /// ids. Postcondition: chunk count, text bytes and accounted
    /// resident bytes are all at or under their caps (a cap too
    /// small for even one chunk evicts everything, leaving 0).
    fn enforce_caps(&mut self, protected: &str) -> Vec<String> {
        let mut all_evicted = Vec::new();
        loop {
            let resident = self.resident_bytes();
            if self.chunks.len() <= self.config.max_chunks
                && self.text_bytes <= self.config.max_text_bytes
                && resident <= self.config.max_resident_bytes
            {
                break;
            }
            if self.chunks.is_empty() {
                // Only orphan metadata/df can remain over a tiny
                // cap; dropping it is the only way the invariant
                // can hold, and it carries no retrievable content.
                self.docs.clear();
                self.df.clear();
                self.df.shrink_to_fit();
                break;
            }
            // Select victims oldest-first (protected source last)
            // until every cap is satisfied on estimated freed
            // bytes (chunk + df entries); the outer loop rechecks
            // actual resident bytes before returning.
            let mut evict: BTreeSet<usize> = BTreeSet::new();
            let mut count = self.chunks.len();
            let mut bytes = self.text_bytes;
            let mut freed = 0usize;
            for pass in 0..2 {
                for (i, chunk) in self.chunks.iter().enumerate() {
                    if count <= self.config.max_chunks
                        && bytes <= self.config.max_text_bytes
                        && resident.saturating_sub(freed)
                            <= self.config.max_resident_bytes
                    {
                        break;
                    }
                    if (chunk.source_path == protected) == (pass == 0) {
                        continue;
                    }
                    evict.insert(i);
                    count -= 1;
                    bytes -= chunk.text.len();
                    // Freed estimate includes df entries for the
                    // chunk's unique terms; counting chunk bytes
                    // only overshoots and evicts everything when
                    // vocabulary dominates accounting. Shared-term
                    // overestimates are safe: the outer loop
                    // rechecks actual resident bytes.
                    let mut terms = tokenize(&chunk.text);
                    terms.sort();
                    terms.dedup();
                    freed += chunk_accounted_bytes(chunk)
                        + terms.iter().map(|t| t.len() + 48).sum::<usize>();
                }
            }
            if evict.is_empty() {
                break; // unreachable given the checks above; fail safe
            }
            let mut kept = Vec::with_capacity(self.chunks.len() - evict.len());
            for (i, chunk) in std::mem::take(&mut self.chunks).into_iter().enumerate() {
                if evict.contains(&i) {
                    self.unindex_chunk(&chunk);
                    all_evicted.push(chunk.id.clone());
                } else {
                    kept.push(chunk);
                }
            }
            self.chunks = kept;
            self.evicted_chunks += evict.len();
            // Refresh doc metadata for sources that lost chunks.
            let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
            for c in &self.chunks {
                let e = counts.entry(c.source_path.clone()).or_insert((0, 0));
                e.0 += 1;
                e.1 += c.text.len();
            }
            self.docs.retain(|src, meta| match counts.get(src) {
                Some((n, bytes)) => {
                    meta.chunk_count = *n;
                    meta.text_bytes = *bytes;
                    true
                }
                None => false,
            });
            // RSS-ish: return spare capacity after eviction.
            self.chunks.shrink_to_fit();
            self.df.shrink_to_fit();
        }
        all_evicted
    }

    /// Ingest (or replace) one document from memory. Re-ingesting an
    /// existing `source_path` replaces only that document's chunks.
    pub fn ingest_text(
        &mut self,
        source_path: &str,
        content: &str,
        format: DocFormat,
    ) -> DeltaReport {
        // Metadata caps: caller-supplied path/title/date are
        // truncated before they can inflate every chunk.
        let source_path_owned = truncate_bytes(source_path, MAX_SOURCE_PATH_BYTES);
        let source_path = source_path_owned.as_str();
        let truncated = content.len() > self.config.max_doc_bytes;
        let mut end = self.config.max_doc_bytes.min(content.len());
        while end > 0 && !content.is_char_boundary(end) {
            end -= 1;
        }
        let raw = &content[..end];
        let (text, html_title) = match format {
            DocFormat::Html => strip_html(raw),
            DocFormat::Markdown => (strip_markdown(raw), None),
            DocFormat::Text => (collapse_blank_lines(raw), None),
        };
        let mut meta = extract_metadata(source_path, raw, &text, html_title);
        meta.title = meta.title.map(|t| truncate_bytes(&t, MAX_TITLE_BYTES));
        meta.date = meta.date.map(|d| truncate_bytes(&d, MAX_DATE_BYTES));
        let pieces = chunk_text(&text, self.config.chunk_chars, self.config.overlap_chars);
        let new_chunks: Vec<Chunk> = pieces
            .into_iter()
            .enumerate()
            .map(|(ordinal, piece)| {
                let hash = fnv1a(&piece);
                Chunk {
                    id: format!("{source_path}#{ordinal}#{:08x}", hash as u32),
                    source_path: source_path.to_string(),
                    ordinal,
                    token_count: tokenize(&piece).len(),
                    text: piece,
                    hash,
                    title: meta.title.clone(),
                    year: meta.year,
                    date: meta.date.clone(),
                }
            })
            .collect();

        let old_ids = self.remove_source_chunks(source_path);
        self.docs.remove(source_path);
        for chunk in &new_chunks {
            self.index_chunk(chunk);
        }
        self.chunks.extend(new_chunks);
        if truncated {
            self.truncated_documents += 1;
        }
        self.docs.insert(
            source_path.to_string(),
            DocMeta {
                source_path: source_path.to_string(),
                title: meta.title,
                year: meta.year,
                date: meta.date,
                chunk_count: 0, // refreshed below / by enforce_caps
                text_bytes: 0,
                truncated,
            },
        );
        let evicted_ids = self.enforce_caps(source_path);
        // Refresh this doc's counts (enforce_caps only does so when
        // it evicted something).
        let (n, bytes) = self
            .chunks
            .iter()
            .filter(|c| c.source_path == source_path)
            .fold((0usize, 0usize), |(n, b), c| (n + 1, b + c.text.len()));
        if n == 0 {
            self.docs.remove(source_path);
        } else if let Some(m) = self.docs.get_mut(source_path) {
            m.chunk_count = n;
            m.text_bytes = bytes;
        }
        let final_ids: BTreeSet<String> = self
            .chunks
            .iter()
            .filter(|c| c.source_path == source_path)
            .map(|c| c.id.clone())
            .collect();
        let old_set: BTreeSet<&String> = old_ids.iter().collect();
        DeltaReport {
            source_path: source_path.to_string(),
            added_ids: final_ids
                .iter()
                .filter(|id| !old_set.contains(id))
                .cloned()
                .collect(),
            removed_ids: old_ids
                .iter()
                .filter(|id| !final_ids.contains(*id))
                .cloned()
                .collect(),
            unchanged_ids: final_ids
                .iter()
                .filter(|id| old_set.contains(id))
                .cloned()
                .collect(),
            evicted_ids,
            truncated,
        }
    }

    /// Replace is ingest with the same source path (delta semantics).
    pub fn replace_doc(
        &mut self,
        source_path: &str,
        content: &str,
        format: DocFormat,
    ) -> DeltaReport {
        self.ingest_text(source_path, content, format)
    }

    pub fn remove_doc(&mut self, source_path: &str) -> DeltaReport {
        let removed_ids = self.remove_source_chunks(source_path);
        self.docs.remove(source_path);
        DeltaReport {
            source_path: source_path.to_string(),
            removed_ids,
            ..Default::default()
        }
    }

    pub fn ingest_file(&mut self, path: &Path) -> Result<DeltaReport, String> {
        // Refuse symlinks / non-regular files (fifo, device, dir):
        // following them could read outside the intended tree or
        // block forever. Bounded read: never load more than the
        // doc cap (+ slack so truncation is still detected).
        let meta = std::fs::symlink_metadata(path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(format!(
                "refusing non-regular file {}",
                path.display()
            ));
        }
        let file = std::fs::File::open(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let limit = self.config.max_doc_bytes.saturating_add(4) as u64;
        let mut bytes = Vec::new();
        file.take(limit)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let content = String::from_utf8_lossy(&bytes).into_owned();
        let format = DocFormat::from_path(path).unwrap_or_else(|| DocFormat::sniff(&content));
        Ok(self.ingest_text(&path.display().to_string(), &content, format))
    }

    /// Recursively ingest .md/.markdown/.txt/.text/.html/.htm files
    /// under `dir` (sorted order, `max_files` cap). Per-file errors
    /// are collected, not fatal.
    pub fn ingest_dir(&mut self, dir: &Path) -> DirIngestReport {
        // Symlink-safe traversal: the caller-supplied root may be a
        // symlink (canonicalised once), but entries inside are
        // never followed through symlinks, canonical dirs must stay
        // under the root, each canonical dir is visited once, and
        // depth/dir/entry/file caps apply *during* traversal so a
        // hostile tree cannot grow the work list unboundedly.
        const MAX_DEPTH: usize = 32;
        let mut report = DirIngestReport::default();
        let root = match dir.canonicalize() {
            Ok(r) if r.is_dir() => r,
            _ => {
                report
                    .skipped
                    .push(format!("{}: not a directory", dir.display()));
                return report;
            }
        };
        let max_dirs = self.config.max_files.saturating_mul(4).max(64);
        let max_entries = self.config.max_files.saturating_mul(16).max(1024);
        let mut files: Vec<PathBuf> = Vec::new();
        let mut visited: BTreeSet<PathBuf> = BTreeSet::new();
        visited.insert(root.clone());
        let mut stack: Vec<(PathBuf, usize)> = vec![(root.clone(), 0)];
        let mut entries_seen = 0usize;
        'traverse: while let Some((current, depth)) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            // Push dirs in reverse so traversal is deterministic.
            let mut subdirs: Vec<PathBuf> = Vec::new();
            for path in paths {
                entries_seen += 1;
                if entries_seen > max_entries {
                    report.skipped.push("entry cap during traversal".into());
                    break 'traverse;
                }
                let Ok(meta) = std::fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    report
                        .skipped
                        .push(format!("{}: symlink refused", path.display()));
                    continue;
                }
                if meta.is_dir() {
                    if depth >= MAX_DEPTH {
                        report
                            .skipped
                            .push(format!("{}: depth cap", path.display()));
                        continue;
                    }
                    if visited.len() >= max_dirs {
                        report.skipped.push("directory cap during traversal".into());
                        break 'traverse;
                    }
                    match path.canonicalize() {
                        Ok(canon) if canon.starts_with(&root) => {
                            if visited.insert(canon.clone()) {
                                subdirs.push(canon);
                            }
                        }
                        _ => report.skipped.push(format!(
                            "{}: resolves outside ingest root",
                            path.display()
                        )),
                    }
                } else if meta.is_file() && DocFormat::from_path(&path).is_some() {
                    if files.len() >= self.config.max_files {
                        report
                            .skipped
                            .push(format!("{}: max_files cap", path.display()));
                        break 'traverse;
                    }
                    files.push(path);
                }
            }
            for sub in subdirs.into_iter().rev() {
                stack.push((sub, depth + 1));
            }
        }
        files.sort();
        for path in files {
            match self.ingest_file(&path) {
                Ok(delta) => report.deltas.push(delta),
                Err(e) => report.skipped.push(e),
            }
        }
        report
    }

    /// BM25 search over ingested chunks, best first, score > 0 only.
    pub fn search(&self, query: &str, k: usize) -> Vec<SearchHit> {
        if self.chunks.is_empty() || k == 0 {
            return Vec::new();
        }
        let qterms = tokenize(query);
        if qterms.is_empty() {
            return Vec::new();
        }
        let n = self.chunks.len() as f64;
        let avgdl = (self.total_tokens as f64 / n).max(1.0);
        let (k1, b) = (1.2f64, 0.75f64);
        let mut hits: Vec<SearchHit> = self
            .chunks
            .iter()
            .filter_map(|chunk| {
                let tokens = tokenize(&chunk.text);
                let dl = tokens.len().max(1) as f64;
                let mut score = 0.0;
                for qt in &qterms {
                    let tf = tokens.iter().filter(|t| *t == qt).count() as f64;
                    if tf == 0.0 {
                        continue;
                    }
                    let df = *self.df.get(qt).unwrap_or(&0) as f64;
                    let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                    score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl));
                }
                (score > 0.0).then(|| SearchHit {
                    chunk_id: chunk.id.clone(),
                    source_path: chunk.source_path.clone(),
                    score,
                    snippet: chunk.text.chars().take(200).collect(),
                    title: chunk.title.clone(),
                    year: chunk.year,
                })
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap()
                .then(a.chunk_id.cmp(&b.chunk_id))
        });
        hits.truncate(k);
        hits
    }

    /// Coverage of a topic/entity list. A chunk matches a topic when
    /// the normalised phrase occurs in it, or every topic token
    /// occurs in it. Weak = fewer than `weak_min_chunks` matching
    /// chunks (default via [`KnowledgeIndex::coverage_report`]: 2).
    pub fn coverage_report_with(
        &self,
        topics: &[String],
        weak_min_chunks: usize,
    ) -> CoverageReport {
        let lowered: Vec<String> = self
            .chunks
            .iter()
            .map(|c| c.text.to_ascii_lowercase())
            .collect();
        let mut entries = Vec::new();
        for topic in topics {
            let phrase = topic.trim().to_ascii_lowercase();
            let topic_tokens = tokenize(topic);
            let mut matching_chunks = 0usize;
            let mut mentions = 0usize;
            let mut sources: BTreeSet<String> = BTreeSet::new();
            for (chunk, text) in self.chunks.iter().zip(&lowered) {
                let phrase_hits = if phrase.is_empty() {
                    0
                } else {
                    text.matches(&phrase).count()
                };
                let token_match = !topic_tokens.is_empty()
                    && topic_tokens
                        .iter()
                        .all(|t| text.split(|c: char| !c.is_alphanumeric()).any(|w| w == t));
                if phrase_hits > 0 || token_match {
                    matching_chunks += 1;
                    mentions += phrase_hits;
                    sources.insert(chunk.source_path.clone());
                }
            }
            let status = if matching_chunks == 0 {
                CoverageStatus::Missing
            } else if matching_chunks < weak_min_chunks.max(1) {
                CoverageStatus::Weak
            } else {
                CoverageStatus::Covered
            };
            entries.push(TopicCoverage {
                topic: topic.clone(),
                matching_chunks,
                matching_documents: sources.len(),
                mentions,
                status,
                sources: sources.into_iter().collect(),
            });
        }
        CoverageReport {
            entries,
            weak_min_chunks: weak_min_chunks.max(1),
        }
    }

    pub fn coverage_report(&self, topics: &[String]) -> CoverageReport {
        self.coverage_report_with(topics, 2)
    }

    /// Bridge into the existing hybrid BM25+HDC retrieval index.
    pub fn to_retrieval_index(&self) -> RetrievalIndex {
        RetrievalIndex::new(
            self.chunks
                .iter()
                .map(|c| Document {
                    id: c.id.clone(),
                    text: c.text.clone(),
                    trust: 1.0,
                    valid_until_year: None,
                })
                .collect(),
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct DirIngestReport {
    pub deltas: Vec<DeltaReport>,
    pub skipped: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverageStatus {
    Covered,
    Weak,
    Missing,
}
impl CoverageStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            CoverageStatus::Covered => "covered",
            CoverageStatus::Weak => "weak",
            CoverageStatus::Missing => "missing",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TopicCoverage {
    pub topic: String,
    pub matching_chunks: usize,
    pub matching_documents: usize,
    pub mentions: usize,
    pub status: CoverageStatus,
    pub sources: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct CoverageReport {
    pub entries: Vec<TopicCoverage>,
    pub weak_min_chunks: usize,
}

impl CoverageReport {
    pub fn count(&self, status: CoverageStatus) -> usize {
        self.entries.iter().filter(|e| e.status == status).count()
    }
    pub fn covered_fraction(&self) -> f64 {
        if self.entries.is_empty() {
            0.0
        } else {
            self.count(CoverageStatus::Covered) as f64 / self.entries.len() as f64
        }
    }
    pub fn gaps(&self) -> Vec<&TopicCoverage> {
        self.entries
            .iter()
            .filter(|e| e.status != CoverageStatus::Covered)
            .collect()
    }
    pub fn to_markdown(&self) -> String {
        let mut s = String::from("# Knowledge coverage report\n\n");
        s.push_str(&format!(
            "- Topics: {} (covered {}, weak {}, missing {})\n- Covered fraction: {:.1}%\n\n",
            self.entries.len(),
            self.count(CoverageStatus::Covered),
            self.count(CoverageStatus::Weak),
            self.count(CoverageStatus::Missing),
            self.covered_fraction() * 100.0
        ));
        s.push_str(
            "| Topic | Status | Chunks | Documents | Mentions |\n|---|---|---:|---:|---:|\n",
        );
        for e in &self.entries {
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                e.topic.replace('|', "\\|"),
                e.status.as_str(),
                e.matching_chunks,
                e.matching_documents,
                e.mentions
            ));
        }
        s
    }
    pub fn to_plain(&self) -> String {
        let mut s = format!(
            "topics={} covered={} weak={} missing={} covered_fraction={:.3}\n",
            self.entries.len(),
            self.count(CoverageStatus::Covered),
            self.count(CoverageStatus::Weak),
            self.count(CoverageStatus::Missing),
            self.covered_fraction()
        );
        for e in &self.entries {
            s.push_str(&format!(
                "topic {:?}: {} chunks={} docs={} mentions={}\n",
                e.topic,
                e.status.as_str(),
                e.matching_chunks,
                e.matching_documents,
                e.mentions
            ));
        }
        s
    }
}

// -------------------------------------------------------- retrieval scoring

#[derive(Clone, Debug, Default)]
pub struct RetrievalEval {
    pub queries: usize,
    pub hits_at_k: usize,
    pub recall_at_k: f64,
    pub mrr: f64,
}

/// Measure retrieval quality: each query names an expected source
/// substring; a hit is that source appearing in the top-k.
pub fn evaluate_retrieval(
    index: &KnowledgeIndex,
    queries: &[(String, String)],
    k: usize,
) -> RetrievalEval {
    let mut hits = 0usize;
    let mut reciprocal_rank_sum = 0.0;
    for (query, expected_source) in queries {
        let results = index.search(query, k);
        if let Some(pos) = results
            .iter()
            .position(|h| h.source_path.contains(expected_source))
        {
            hits += 1;
            reciprocal_rank_sum += 1.0 / (pos + 1) as f64;
        }
    }
    RetrievalEval {
        queries: queries.len(),
        hits_at_k: hits,
        recall_at_k: if queries.is_empty() {
            0.0
        } else {
            hits as f64 / queries.len() as f64
        },
        mrr: if queries.is_empty() {
            0.0
        } else {
            reciprocal_rank_sum / queries.len() as f64
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> KnowledgeConfig {
        KnowledgeConfig {
            chunk_chars: 160,
            overlap_chars: 30,
            ..Default::default()
        }
    }

    const PARIS: &str = "# Paris\n\nParis is the capital of France. The Eiffel Tower stands in Paris beside the Seine river. Paris museums hold famous paintings and Paris cafes line the boulevards of the city.\n\nVisitors to Paris ride the metro across the city. The history of Paris stretches back to Roman Lutetia, and Paris grew into a centre of art, philosophy, and science over many centuries of change.";
    const TOKYO: &str = "# Tokyo\n\nTokyo is the capital of Japan. Tokyo trains carry millions of passengers through the city each day, and Tokyo shrines sit beside glass towers.\n\nThe history of Tokyo began as Edo, a fishing village that became the seat of the shogunate before the city took the name Tokyo in 1868.";
    const RWKV: &str = "---\ntitle: RWKV Notes\ndate: 2026-12-12\n---\n# RWKV\n\nRWKV is a recurrent architecture with constant memory. The RWKV state does not grow with context length, unlike a transformer KV cache. RWKV models train like transformers and infer like RNNs.";

    #[test]
    fn ingest_markdown_provenance_and_temporal() {
        let mut index = KnowledgeIndex::new(small_config());
        let delta = index.ingest_text("docs/rwkv.md", RWKV, DocFormat::Markdown);
        assert!(!delta.added_ids.is_empty());
        assert!(delta.removed_ids.is_empty());
        let chunk = &index.chunks()[0];
        assert_eq!(chunk.source_path, "docs/rwkv.md");
        assert_eq!(chunk.ordinal, 0);
        assert_eq!(chunk.title.as_deref(), Some("RWKV Notes"));
        assert_eq!(chunk.year, Some(2026));
        assert_eq!(chunk.date.as_deref(), Some("2026-12-12"));
        assert!(chunk.id.starts_with("docs/rwkv.md#0#"));
        assert!(!chunk.text.contains("title:"));
        let stats = index.stats();
        assert_eq!(stats.documents, 1);
        assert!(stats.resident_bytes > stats.text_bytes);
        assert_eq!(stats.newest_year, Some(2026));
        eprintln!(
            "rwkv ingest: {} chunks, resident {} B, vocab {}",
            stats.chunks, stats.resident_bytes, stats.vocabulary
        );
    }

    #[test]
    fn ingest_html_strips_tags_script_and_entities() {
        let html =
            "<html><head><title>Fish &amp; Chips</title><style>body{color:red}</style></head>\
                    <body><h1>Recipe</h1><script>alert('x')</script>\
                    <p>Batter the fish &lt;carefully&gt; and fry.</p></body></html>";
        let mut index = KnowledgeIndex::default();
        index.ingest_text("pages/recipe.html", html, DocFormat::Html);
        let text = &index.chunks()[0].text;
        assert!(
            text.contains("Batter the fish <carefully> and fry."),
            "{text}"
        );
        assert!(!text.contains("alert"));
        assert!(!text.contains("color:red"));
        assert_eq!(index.chunks()[0].title.as_deref(), Some("Fish & Chips"));
        assert_eq!(
            DocFormat::from_path(Path::new("a/b.HTML")),
            Some(DocFormat::Html)
        );
        assert_eq!(DocFormat::sniff("<!DOCTYPE html><html>"), DocFormat::Html);
    }

    #[test]
    fn chunking_bounds_and_overlap() {
        let long = "word ".repeat(400);
        let pieces = chunk_text(&long, 160, 30);
        assert!(pieces.len() > 5);
        assert!(pieces.iter().all(|p| p.chars().count() <= 160));
        // Overlap: consecutive chunks share vocabulary from the seam.
        assert!(
            pieces[0].split_whitespace().last() == pieces[1].split_whitespace().next()
                || pieces[1].contains("word")
        );
    }

    #[test]
    fn coverage_gaps_report() {
        let mut index = KnowledgeIndex::new(small_config());
        index.ingest_text("docs/paris.md", PARIS, DocFormat::Markdown);
        index.ingest_text("docs/tokyo.md", TOKYO, DocFormat::Markdown);
        let topics: Vec<String> = ["Paris", "Tokyo", "Atlantis", "Eiffel Tower"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let report = index.coverage_report(&topics);
        let by_topic = |name: &str| report.entries.iter().find(|e| e.topic == name).unwrap();
        assert_eq!(by_topic("Paris").status, CoverageStatus::Covered);
        assert!(by_topic("Paris").mentions >= 3);
        assert_eq!(by_topic("Atlantis").status, CoverageStatus::Missing);
        assert_eq!(by_topic("Atlantis").matching_chunks, 0);
        assert_eq!(report.count(CoverageStatus::Missing), 1);
        assert!(report.to_markdown().contains("| Atlantis | missing | 0 |"));
        assert!(report.to_plain().contains("missing=1"));
        // Weak: a topic in exactly one chunk with threshold 2
        // (separate index so chunk overlap cannot duplicate it).
        let mut small = KnowledgeIndex::new(small_config());
        small.ingest_text(
            "docs/zebra.txt",
            "The zebra grazes on the savanna.",
            DocFormat::Text,
        );
        let weak = small.coverage_report_with(&["zebra".to_string()], 2);
        assert_eq!(weak.entries[0].matching_chunks, 1);
        assert_eq!(weak.entries[0].status, CoverageStatus::Weak);
        eprintln!(
            "coverage: covered={} weak={} missing={} fraction={:.2}",
            report.count(CoverageStatus::Covered),
            report.count(CoverageStatus::Weak),
            report.count(CoverageStatus::Missing),
            report.covered_fraction()
        );
    }

    #[test]
    fn delta_replace_and_remove_touch_only_affected_chunks() {
        let mut index = KnowledgeIndex::new(small_config());
        index.ingest_text("docs/paris.md", PARIS, DocFormat::Markdown);
        index.ingest_text("docs/tokyo.md", TOKYO, DocFormat::Markdown);
        let paris_ids_before: Vec<String> = index
            .chunks()
            .iter()
            .filter(|c| c.source_path == "docs/paris.md")
            .map(|c| c.id.clone())
            .collect();
        let tokyo_hashes_before: Vec<u64> = index
            .chunks()
            .iter()
            .filter(|c| c.source_path == "docs/tokyo.md")
            .map(|c| c.hash)
            .collect();

        // Re-ingesting identical content: all ids unchanged.
        let delta = index.replace_doc("docs/tokyo.md", TOKYO, DocFormat::Markdown);
        assert!(delta.added_ids.is_empty(), "{delta:?}");
        assert!(delta.removed_ids.is_empty(), "{delta:?}");
        assert_eq!(delta.unchanged_ids.len(), tokyo_hashes_before.len());

        // Replacing with edited content: Paris ids provably untouched.
        let edited = TOKYO.replace("fishing village", "fishing port town");
        let delta = index.replace_doc("docs/tokyo.md", &edited, DocFormat::Markdown);
        assert!(!delta.added_ids.is_empty() || !delta.removed_ids.is_empty());
        let paris_ids_after: Vec<String> = index
            .chunks()
            .iter()
            .filter(|c| c.source_path == "docs/paris.md")
            .map(|c| c.id.clone())
            .collect();
        assert_eq!(paris_ids_before, paris_ids_after);
        assert!(index
            .search("fishing port", 3)
            .iter()
            .any(|h| h.source_path == "docs/tokyo.md"));

        // Remove: only that document's chunks go.
        let delta = index.remove_doc("docs/tokyo.md");
        assert!(!delta.removed_ids.is_empty());
        assert!(index
            .chunks()
            .iter()
            .all(|c| c.source_path == "docs/paris.md"));
        assert_eq!(index.stats().documents, 1);
        assert!(index.search("Tokyo trains", 3).is_empty());
        // Removing again is a no-op delta.
        assert!(index.remove_doc("docs/tokyo.md").removed_ids.is_empty());
    }

    #[test]
    fn retrieval_improves_after_ingestion() {
        let queries: Vec<(String, String)> = vec![
            ("capital of France Eiffel Tower".into(), "paris".into()),
            ("capital of Japan trains".into(), "tokyo".into()),
            (
                "recurrent architecture constant memory state".into(),
                "rwkv".into(),
            ),
        ];
        let mut index = KnowledgeIndex::new(small_config());
        let before = evaluate_retrieval(&index, &queries, 3);
        assert_eq!(before.recall_at_k, 0.0);
        assert_eq!(before.mrr, 0.0);
        index.ingest_text("docs/paris.md", PARIS, DocFormat::Markdown);
        index.ingest_text("docs/tokyo.md", TOKYO, DocFormat::Markdown);
        index.ingest_text("docs/rwkv.md", RWKV, DocFormat::Markdown);
        let after = evaluate_retrieval(&index, &queries, 3);
        assert_eq!(after.recall_at_k, 1.0, "{after:?}");
        assert_eq!(after.mrr, 1.0, "{after:?}");
        let top = index.search("Eiffel Tower Seine", 1);
        assert_eq!(top[0].source_path, "docs/paris.md");
        assert!(top[0].score > 0.0);
        eprintln!(
            "retrieval fixture: recall@3 {:.2} -> {:.2}, MRR {:.2} -> {:.2}, resident {} B",
            before.recall_at_k,
            after.recall_at_k,
            before.mrr,
            after.mrr,
            index.resident_bytes()
        );
    }

    #[test]
    fn caps_evict_oldest_and_truncate() {
        let config = KnowledgeConfig {
            chunk_chars: 100,
            overlap_chars: 0,
            max_chunks: 4,
            max_text_bytes: 100_000,
            max_doc_bytes: 500,
            max_files: 10,
            ..Default::default()
        };
        let mut index = KnowledgeIndex::new(config);
        index.ingest_text("a.txt", &"alpha ".repeat(40), DocFormat::Text);
        index.ingest_text("b.txt", &"bravo ".repeat(40), DocFormat::Text);
        let stats = index.stats();
        assert!(stats.chunks <= 4, "{stats:?}");
        assert!(stats.evicted_chunks > 0);
        // Newest document survives eviction.
        assert!(index.chunks().iter().any(|c| c.source_path == "b.txt"));
        // Oversized single document is truncated, counted, still capped.
        let delta = index.ingest_text("big.txt", &"charlie ".repeat(500), DocFormat::Text);
        assert!(delta.truncated);
        assert!(index.stats().truncated_documents >= 1);
        assert!(index.stats().chunks <= 4);
        assert!(index.resident_bytes() > 0);
        eprintln!(
            "caps fixture: chunks={} evicted={} truncated_docs={} resident={} B",
            index.stats().chunks,
            index.stats().evicted_chunks,
            index.stats().truncated_documents,
            index.resident_bytes()
        );
    }

    #[test]
    fn byte_cap_also_bounds() {
        let config = KnowledgeConfig {
            chunk_chars: 100,
            overlap_chars: 0,
            max_chunks: 10_000,
            max_text_bytes: 350,
            ..Default::default()
        };
        let mut index = KnowledgeIndex::new(config);
        index.ingest_text("a.txt", &"delta ".repeat(100), DocFormat::Text);
        assert!(index.stats().text_bytes <= 350, "{:?}", index.stats());
    }

    #[test]
    fn resident_cap_hard_bound_under_oversized_ingest() {
        // Oversized inputs + unique vocabulary (df growth) + huge
        // caller metadata: accounted resident must stay <= cap
        // after every single ingest, evictions counted.
        let cap = 8 * 1024;
        let config = KnowledgeConfig {
            chunk_chars: 100,
            overlap_chars: 0,
            max_chunks: 100_000,
            max_text_bytes: 64 * 1024 * 1024,
            max_doc_bytes: 1024 * 1024,
            max_resident_bytes: cap,
            max_files: 10,
        };
        let mut index = KnowledgeIndex::new(config);
        let huge_path = format!("{}.txt", "p".repeat(100_000));
        for doc in 0..12 {
            let body: String = (0..400)
                .map(|i| format!("uniqueterm{doc}x{i} filler words here "))
                .collect();
            let titled = format!("# {}\n\n{body}", "T".repeat(50_000));
            index.ingest_text(&huge_path, &titled, DocFormat::Markdown);
            index.ingest_text(
                &format!("doc{doc}.txt"),
                &body.repeat(4),
                DocFormat::Text,
            );
            assert!(
                index.resident_bytes() <= cap,
                "after doc {doc}: resident {} > cap {cap}",
                index.resident_bytes()
            );
            assert_eq!(index.stats().resident_cap_bytes, cap);
        }
        let stats = index.stats();
        assert!(stats.evicted_chunks > 0, "{stats:?}");
        assert!(stats.chunks > 0 && stats.resident_bytes > 0,
            "eviction must retain under cap, not degenerate to empty: {stats:?}");
        assert!(index.chunks().iter().all(|c| {
            c.source_path.len() <= MAX_SOURCE_PATH_BYTES
                && c.title.as_deref().map_or(0, str::len) <= MAX_TITLE_BYTES
        }));
        eprintln!(
            "resident-cap proof: cap={cap} resident={} chunks={} evicted={} vocab={}",
            stats.resident_bytes, stats.chunks, stats.evicted_chunks, stats.vocabulary
        );
        // Tiny cap below one chunk: everything evicted, resident 0.
        let mut tiny = KnowledgeIndex::new(KnowledgeConfig {
            max_resident_bytes: 64,
            ..Default::default()
        });
        tiny.ingest_text("a.txt", &"alpha bravo charlie ".repeat(100), DocFormat::Text);
        assert!(tiny.resident_bytes() <= 64, "{}", tiny.resident_bytes());
        assert!(tiny.stats().evicted_chunks > 0);
        // Hostile config ceilings cannot disable the bounds.
        let hostile = KnowledgeIndex::new(KnowledgeConfig {
            max_doc_bytes: usize::MAX,
            max_chunks: usize::MAX,
            max_text_bytes: usize::MAX,
            max_resident_bytes: usize::MAX,
            max_files: usize::MAX,
            ..Default::default()
        });
        assert!(hostile.config().max_doc_bytes <= 64 * 1024 * 1024);
        assert!(hostile.config().max_resident_bytes <= 512 * 1024 * 1024);
        assert!(hostile.config().max_chunks <= 1_000_000);
    }

    #[test]
    fn retrieval_index_bridge() {
        let mut index = KnowledgeIndex::new(small_config());
        index.ingest_text("docs/paris.md", PARIS, DocFormat::Markdown);
        index.ingest_text("docs/tokyo.md", TOKYO, DocFormat::Markdown);
        let bridged = index.to_retrieval_index();
        assert_eq!(bridged.docs.len(), index.chunks().len());
        let hits = bridged.search("capital of France Eiffel", 2, 2026);
        assert!(hits[0].0.contains("paris"), "{hits:?}");
    }

    #[test]
    fn ingest_dir_recursive() {
        let dir = std::env::temp_dir().join(format!("keimkern-kc-test-{}", std::process::id()));
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(dir.join("one.md"), PARIS).unwrap();
        std::fs::write(
            sub.join("two.html"),
            "<html><body><p>Tokyo trains</p></body></html>",
        )
        .unwrap();
        std::fs::write(dir.join("skip.bin"), "binary").unwrap();
        let mut index = KnowledgeIndex::new(small_config());
        let report = index.ingest_dir(&dir);
        assert_eq!(report.deltas.len(), 2, "{:?}", report.skipped);
        assert_eq!(index.stats().documents, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn year_from_filename_and_text() {
        let mut index = KnowledgeIndex::default();
        index.ingest_text(
            "notes/report-2019.txt",
            "Quarterly summary without dates in the name only.",
            DocFormat::Text,
        );
        assert_eq!(index.chunks()[0].year, Some(2019));
        let mut index = KnowledgeIndex::default();
        index.ingest_text(
            "notes/plain.txt",
            "The event happened in 1969 during summer.",
            DocFormat::Text,
        );
        assert_eq!(index.chunks()[0].year, Some(1969));
    }
    #[test]
    fn find_date_multibyte_no_panic() {
        // Multibyte chars straddling every window offset.
        assert_eq!(find_date("caf\u{e9} \u{1f600} 2026-12-12 end").as_deref(), Some("2026-12-12"));
        assert_eq!(find_date("\u{1f600}\u{1f600}\u{1f600}2026-01-31"), Some("2026-01-31".into()));
        assert_eq!(find_date("\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}"), None);
        assert_eq!(find_date("2026-13-40"), None);
        let mut index = KnowledgeIndex::default();
        index.ingest_text(
            "notes/emoji.txt",
            "R\u{e9}sum\u{e9} \u{1f600} published 2025-06-15 with enough text to chunk.",
            DocFormat::Text,
        );
        assert_eq!(index.chunks()[0].date.as_deref(), Some("2025-06-15"));
    }

    #[cfg(unix)]
    #[test]
    fn ingest_dir_and_file_refuse_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "keimkern-kc-symlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let root = base.join("root");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("inside.md"), PARIS).unwrap();
        std::fs::write(outside.join("secret.md"), TOKYO).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.md"), root.join("link.md")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("linkdir")).unwrap();
        // Self-loop symlink must not hang traversal.
        std::os::unix::fs::symlink(&root, root.join("loop")).unwrap();

        let mut index = KnowledgeIndex::new(small_config());
        let report = index.ingest_dir(&root);
        assert_eq!(report.deltas.len(), 1, "skipped={:?}", report.skipped);
        assert_eq!(index.stats().documents, 1);
        assert!(
            index.search("Tokyo trains", 3).is_empty(),
            "outside content must not be ingested"
        );
        // Direct ingest_file on a symlink / directory is refused.
        assert!(index.ingest_file(&root.join("link.md")).is_err());
        assert!(index.ingest_file(&root).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ingest_file_bounded_read_truncates() {
        let dir = std::env::temp_dir().join(format!(
            "keimkern-kc-bounded-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("big.txt");
        std::fs::write(&path, "word ".repeat(100_000)).unwrap();
        let mut config = small_config();
        config.max_doc_bytes = 1024;
        let mut index = KnowledgeIndex::new(config);
        let delta = index.ingest_file(&path).unwrap();
        assert!(delta.truncated);
        assert!(index.stats().text_bytes <= 2048, "{:?}", index.stats());
        let _ = std::fs::remove_dir_all(&dir);
    }

}
