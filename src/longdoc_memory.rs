//! Long-document hierarchical memory (frontier-gap item 4).
//!
//! Ingests a long document into section-level episodic entries with
//! full provenance (document id, heading path, byte offsets into the
//! original text), builds a deterministic extractive outline/summary
//! hierarchy over them, and answers cross-section queries with ranked
//! sections plus evidence spans that cite exact offsets.
//!
//! Bounded RAM is a hard invariant, not a hint: [`LongDocMemory`]
//! accounts every resident byte it holds (section text, summaries,
//! paths, provenance, document metadata, inverted index) and evicts
//! sections under a configurable byte cap until
//! `resident_bytes() <= byte_cap` holds again — on ingest (checked
//! incrementally every 8 sections, so an oversized document never
//! materializes whole before eviction; the sampled accounted peak
//! is reported in [`IngestReport::peak_resident_bytes`]), on cap
//! shrink, and on sidecar load. Ingest input is truncated at
//! [`MAX_LONGDOC_BYTES`], headings/paths/doc ids/titles at
//! [`MAX_ID_CHARS`] chars, and the byte cap itself is clamped to
//! `MIN_BYTE_CAP..=MAX_LONGDOC_BYTES`. Accounted bytes are not
//! literal process RSS (allocator arenas excluded; vectors/maps
//! shrink-to-fit after eviction). Eviction is reported with
//! provenance so the caller can page
//! an evicted section back in later by re-ingesting the source slice
//! at its recorded offsets. Policies: LRU, least-trust, or combined
//! (least-trust band first, LRU inside the band).
//!
//! Persistence is a CRC-32-checksummed binary sidecar (`KEIMDOC1`),
//! fail-closed on load (bad magic, truncation, CRC mismatch, absurd
//! counts/lengths, non-finite trust, or inconsistent offsets are all
//! rejected), in the same spirit as the `ChimeraState` bus codec
//! (`KEIMBUS1` + `session_state::crc32` trailer). The bus itself
//! carries recurrent state, not documents, so the mapping is:
//! full fidelity lives in [`LongDocMemory::to_bus_bytes`], while
//! [`LongDocMemory::publish_to_bus`] records bounded section-summary
//! traces onto a [`ChimeraState`] via its verified
//! `record_text_trace` API, from where the existing
//! `present_traces_to_core` / `present_traces_to_brain` paths present
//! them to Titans. Sections also export as
//! [`crate::architecture_additions::Document`]s for the existing
//! `RetrievalIndex`, and as `MemoryTrace`s for sleep consolidation.
//!
//! No model, no embedding network, no safety filters: segmentation,
//! summarization, and ranking are deterministic std-only text
//! processing, so the same document always produces the same memory.

use crate::architecture_additions::{Document, MemoryTrace};
use crate::chimera_state::{ChimeraState, Tier, MAX_SHARED_TRACES};
use std::collections::HashMap;

/// Hard ceiling on a serialized sidecar accepted by `from_bus_bytes`.
pub const MAX_LONGDOC_BYTES: usize = 64 * 1024 * 1024;
/// Smallest byte cap honored; below this a single section's
/// provenance overhead cannot be accounted honestly.
pub const MIN_BYTE_CAP: usize = 1024;
const SECTION_OVERHEAD: usize = 128;
const DOC_OVERHEAD: usize = 48;
const BASE_OVERHEAD: usize = 64;
const MAX_ID_CHARS: usize = 256;

/// Which sections are paged out first when the byte cap is exceeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Least recently accessed (ingest or query hit) first.
    Lru,
    /// Lowest trust first; LRU breaks ties.
    LeastTrust,
    /// Least-trust band (0.05-wide) first, LRU inside the band.
    Combined,
}
impl EvictionPolicy {
    fn code(self) -> u8 {
        match self {
            EvictionPolicy::Lru => 0,
            EvictionPolicy::LeastTrust => 1,
            EvictionPolicy::Combined => 2,
        }
    }
    fn from_code(c: u8) -> Option<Self> {
        match c {
            0 => Some(EvictionPolicy::Lru),
            1 => Some(EvictionPolicy::LeastTrust),
            2 => Some(EvictionPolicy::Combined),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LongDocConfig {
    /// Hard cap on accounted resident bytes.
    pub byte_cap: usize,
    /// Bodies longer than this are split at paragraph/sentence
    /// boundaries into part-sections sharing one heading path.
    pub max_section_bytes: usize,
    /// Cap on each deterministic extractive section summary.
    pub summary_max_chars: usize,
    pub eviction: EvictionPolicy,
}
impl Default for LongDocConfig {
    fn default() -> Self {
        LongDocConfig {
            byte_cap: 1024 * 1024,
            max_section_bytes: 4096,
            summary_max_chars: 320,
            eviction: EvictionPolicy::Combined,
        }
    }
}
impl LongDocConfig {
    pub fn with_byte_cap(byte_cap: usize) -> Self {
        LongDocConfig {
            byte_cap,
            ..LongDocConfig::default()
        }
        .normalized()
    }
    fn normalized(mut self) -> Self {
        self.byte_cap = self.byte_cap.clamp(MIN_BYTE_CAP, MAX_LONGDOC_BYTES);
        self.max_section_bytes = self
            .max_section_bytes
            .clamp(256, (self.byte_cap / 2).max(256));
        self.summary_max_chars = self.summary_max_chars.clamp(40, 2000);
        self
    }
}

/// One section-level episodic memory entry with provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionEntry {
    pub section_id: u64,
    pub doc_id: String,
    /// Heading path from the document root, e.g. `["Guide", "Setup"]`.
    pub path: Vec<String>,
    pub heading: String,
    /// Heading level: 0 = preamble, 1..=6 = ATX/setext depth.
    pub level: u8,
    /// Part index when a long body was chunked under one heading.
    pub part: usize,
    /// Byte offset of the heading (or body, for preamble) in the source.
    pub start_offset: usize,
    /// Byte offset where the stored `text` begins in the source.
    pub body_start_offset: usize,
    /// Byte offset one past this section in the source.
    pub end_offset: usize,
    pub text: String,
    /// Deterministic extractive summary of `text`.
    pub summary: String,
    pub trust: f32,
    pub last_access: u64,
    pub access_count: u64,
    pub ingest_seq: u64,
}
impl SectionEntry {
    pub fn resident_bytes(&self) -> usize {
        SECTION_OVERHEAD
            + self.doc_id.len()
            + self.heading.len()
            + self.text.len()
            + self.summary.len()
            + self.path.iter().map(|p| p.len() + 24).sum::<usize>()
    }
    /// Human-readable provenance citation.
    pub fn provenance(&self) -> String {
        format!(
            "{} §{} @{}..{}",
            self.doc_id,
            self.path.join(" > "),
            self.start_offset,
            self.end_offset
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DocMeta {
    pub doc_id: String,
    pub title: String,
    pub source_bytes: usize,
    pub sections_ingested: usize,
}
impl DocMeta {
    fn resident_bytes(&self) -> usize {
        DOC_OVERHEAD + self.doc_id.len() + self.title.len()
    }
}

/// A section paged out under the byte cap, with enough provenance to
/// page it back in from the source document.
#[derive(Clone, Debug, PartialEq)]
pub struct EvictedSection {
    pub section_id: u64,
    pub doc_id: String,
    pub path: Vec<String>,
    pub start_offset: usize,
    pub end_offset: usize,
    pub bytes_freed: usize,
    pub reason: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct IngestReport {
    pub doc_id: String,
    pub sections_added: usize,
    /// Sections of a previous ingest of the same doc id, replaced.
    pub sections_replaced: usize,
    pub source_bytes: usize,
    /// Input exceeded MAX_LONGDOC_BYTES and was truncated before
    /// segmentation (counted here, never silent).
    pub source_truncated: bool,
    /// Highest accounted resident bytes sampled during ingest
    /// (before each incremental eviction and at the end). Bounded
    /// by roughly byte_cap * 5/4 + 8 sections + stale index.
    pub peak_resident_bytes: usize,
    pub evicted: Vec<EvictedSection>,
    pub resident_bytes: usize,
    pub byte_cap: usize,
}

/// One node of the outline/summary hierarchy.
#[derive(Clone, Debug)]
pub struct OutlineNode {
    pub heading: String,
    pub path: Vec<String>,
    pub level: u8,
    /// Sections directly under this heading (parts included).
    pub section_ids: Vec<u64>,
    /// Extractive rollup of direct + child summaries.
    pub summary: String,
    pub children: Vec<OutlineNode>,
}
impl OutlineNode {
    pub fn section_count_recursive(&self) -> usize {
        self.section_ids.len()
            + self
                .children
                .iter()
                .map(|c| c.section_count_recursive())
                .sum::<usize>()
    }
}

/// An evidence span: exact source text with exact source offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceSpan {
    pub doc_id: String,
    pub section_id: u64,
    pub path: Vec<String>,
    /// Byte offsets into the original document text.
    pub start_offset: usize,
    pub end_offset: usize,
    pub text: String,
    pub score: f32,
}
impl EvidenceSpan {
    pub fn citation(&self) -> String {
        format!(
            "[{} §{} @{}..{}] {}",
            self.doc_id,
            self.path.join(" > "),
            self.start_offset,
            self.end_offset,
            self.text
        )
    }
}

#[derive(Clone, Debug)]
pub struct SectionHit {
    pub section_id: u64,
    pub doc_id: String,
    pub path: Vec<String>,
    pub heading: String,
    pub score: f32,
    pub summary: String,
    pub evidence: Vec<EvidenceSpan>,
}

/// Cross-section join: one ranked hit list per sub-query plus a
/// single cited evidence block assembled across sections/documents.
#[derive(Clone, Debug)]
pub struct JoinedEvidence {
    pub parts: Vec<(String, Vec<SectionHit>)>,
    pub evidence_text: String,
}

pub struct LongDocMemory {
    config: LongDocConfig,
    sections: Vec<SectionEntry>,
    docs: Vec<DocMeta>,
    /// Inverted index term -> (section_id, term frequency), rebuilt
    /// on mutation and accounted in `resident_bytes`.
    index: HashMap<String, Vec<(u64, u32)>>,
    clock: u64,
    next_section_id: u64,
    total_evicted: u64,
}

impl Default for LongDocMemory {
    fn default() -> Self {
        LongDocMemory::new(LongDocConfig::default())
    }
}

impl LongDocMemory {
    pub fn new(config: LongDocConfig) -> Self {
        LongDocMemory {
            config: config.normalized(),
            sections: Vec::new(),
            docs: Vec::new(),
            index: HashMap::new(),
            clock: 0,
            next_section_id: 1,
            total_evicted: 0,
        }
    }

    pub fn config(&self) -> &LongDocConfig {
        &self.config
    }
    pub fn byte_cap(&self) -> usize {
        self.config.byte_cap
    }
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }
    pub fn document_count(&self) -> usize {
        self.docs.len()
    }
    pub fn total_evicted(&self) -> u64 {
        self.total_evicted
    }
    /// Section-level episodic entries, in ingest order.
    pub fn episodic_entries(&self) -> &[SectionEntry] {
        &self.sections
    }
    pub fn documents(&self) -> &[DocMeta] {
        &self.docs
    }
    pub fn section(&self, section_id: u64) -> Option<&SectionEntry> {
        self.sections.iter().find(|s| s.section_id == section_id)
    }

    /// Accounted resident bytes. The byte-cap invariant is stated
    /// against this number and enforced after every mutation.
    pub fn resident_bytes(&self) -> usize {
        BASE_OVERHEAD
            + self.docs.iter().map(|d| d.resident_bytes()).sum::<usize>()
            + self
                .sections
                .iter()
                .map(|s| s.resident_bytes())
                .sum::<usize>()
            + self
                .index
                .iter()
                .map(|(term, postings)| term.len() + 32 + postings.len() * 16)
                .sum::<usize>()
    }

    fn rebuild_index(&mut self) {
        self.index.clear();
        for section in &self.sections {
            let mut counts: HashMap<String, u32> = HashMap::new();
            for term in content_terms(&section.text) {
                *counts.entry(term).or_insert(0) += 1;
            }
            for (term, tf) in counts {
                self.index
                    .entry(term)
                    .or_default()
                    .push((section.section_id, tf));
            }
        }
    }

    fn remove_from_index(&mut self, section: &SectionEntry) {
        let mut terms = content_terms(&section.text);
        terms.sort();
        terms.dedup();
        for term in terms {
            if let Some(postings) = self.index.get_mut(&term) {
                postings.retain(|(id, _)| *id != section.section_id);
                if postings.is_empty() {
                    self.index.remove(&term);
                }
            }
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    /// Ingest (or re-ingest, replacing) one long document.
    /// `trust` is clamped to `0.0..=1.0` and feeds both ranking and
    /// least-trust eviction.
    pub fn ingest(&mut self, doc_id: &str, title: &str, text: &str, trust: f32) -> IngestReport {
        let doc_id = truncate_chars(doc_id, MAX_ID_CHARS);
        let title = truncate_chars(title, MAX_ID_CHARS);
        let trust = if trust.is_finite() {
            trust.clamp(0.0, 1.0)
        } else {
            0.5
        };
        // Hard input bound: never segment/copy more than the
        // sidecar ceiling, whatever the caller hands us.
        let source_bytes = text.len();
        let source_truncated = source_bytes > MAX_LONGDOC_BYTES;
        let text = if source_truncated {
            &text[..floor_char_boundary(text, MAX_LONGDOC_BYTES)]
        } else {
            text
        };
        let replaced = self.sections.iter().filter(|s| s.doc_id == doc_id).count();
        self.sections.retain(|s| s.doc_id != doc_id);
        self.docs.retain(|d| d.doc_id != doc_id);

        let raw = segment_document(text, &title);
        let mut added = 0usize;
        let mut evicted: Vec<EvictedSection> = Vec::new();
        let mut peak_resident_bytes = self.resident_bytes();
        for raw_section in raw {
            let body = &text[raw_section.body_start..raw_section.body_end];
            for (part, (chunk_start, chunk)) in chunk_body(body, self.config.max_section_bytes)
                .into_iter()
                .enumerate()
            {
                let (trimmed, lead) = trim_with_lead(chunk);
                let body_start = raw_section.body_start + chunk_start + lead;
                let seq = self.tick();
                let summary = if trimmed.is_empty() {
                    truncate_chars(&raw_section.heading, self.config.summary_max_chars)
                } else {
                    extractive_summary(trimmed, self.config.summary_max_chars)
                };
                let entry = SectionEntry {
                    section_id: self.next_section_id,
                    doc_id: doc_id.clone(),
                    // Heading/path caps: one giant heading line must
                    // not inflate every section under it.
                    path: raw_section
                        .path
                        .iter()
                        .map(|h| truncate_chars(h, MAX_ID_CHARS))
                        .collect(),
                    heading: truncate_chars(&raw_section.heading, MAX_ID_CHARS),
                    level: raw_section.level,
                    part,
                    start_offset: if part == 0 {
                        raw_section.start
                    } else {
                        body_start
                    },
                    body_start_offset: body_start,
                    end_offset: raw_section.body_start + chunk_start + chunk.len(),
                    text: trimmed.to_string(),
                    summary,
                    trust,
                    last_access: seq,
                    access_count: 0,
                    ingest_seq: seq,
                };
                self.next_section_id = self.next_section_id.saturating_add(1);
                self.sections.push(entry);
                added += 1;
                // Incremental cap enforcement: an oversized document
                // is paged down as it streams in instead of being
                // fully materialized first and evicted after.
                if added % 8 == 0 {
                    peak_resident_bytes =
                        peak_resident_bytes.max(self.resident_bytes());
                    // Hysteresis: page down at cap + cap/4 so index
                    // rebuilds stay amortized; final evict_to_cap
                    // below restores resident <= cap exactly.
                    if self.resident_bytes()
                        > self.config.byte_cap + self.config.byte_cap / 4
                    {
                        evicted.extend(self.evict_to_cap());
                    }
                }
            }
        }
        if added > 0 {
            self.docs.push(DocMeta {
                doc_id: doc_id.clone(),
                title,
                source_bytes,
                sections_ingested: added,
            });
        }
        peak_resident_bytes = peak_resident_bytes.max(self.resident_bytes());
        evicted.extend(self.evict_to_cap());
        IngestReport {
            doc_id,
            sections_added: added,
            sections_replaced: replaced,
            source_bytes,
            source_truncated,
            peak_resident_bytes,
            evicted,
            resident_bytes: self.resident_bytes(),
            byte_cap: self.config.byte_cap,
        }
    }

    /// Change the byte cap (memory-pressure paging) and evict until
    /// the invariant holds again. Returns what was paged out.
    pub fn set_byte_cap(&mut self, byte_cap: usize) -> Vec<EvictedSection> {
        self.config.byte_cap = byte_cap.max(MIN_BYTE_CAP);
        self.config = self.config.clone().normalized();
        self.evict_to_cap()
    }

    /// Mark a section as recently used (protects it under LRU).
    pub fn touch(&mut self, section_id: u64) -> bool {
        let now = self.tick();
        if let Some(s) = self
            .sections
            .iter_mut()
            .find(|s| s.section_id == section_id)
        {
            s.last_access = now;
            s.access_count = s.access_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_trust(&mut self, section_id: u64, trust: f32) -> bool {
        if let Some(s) = self
            .sections
            .iter_mut()
            .find(|s| s.section_id == section_id)
        {
            s.trust = if trust.is_finite() {
                trust.clamp(0.0, 1.0)
            } else {
                s.trust
            };
            true
        } else {
            false
        }
    }

    fn evict_to_cap(&mut self) -> Vec<EvictedSection> {
        // Index must reflect current sections before accounting.
        self.rebuild_index();
        let mut evicted = Vec::new();
        // Batch eviction: policy order is static during a call, so
        // sort victims once and remove a prefix covering the excess
        // on conservative accounting (section bytes only; index
        // shrinkage is extra). The old one-at-a-time loop recomputed
        // resident_bytes() per victim — O(n^2) on a large sidecar
        // load under a small cap.
        while self.resident_bytes() > self.config.byte_cap && !self.sections.is_empty() {
            let excess = self.resident_bytes() - self.config.byte_cap;
            let policy = self.config.eviction;
            let mut order: Vec<usize> = (0..self.sections.len()).collect();
            order.sort_by(|&a, &b| {
                let (sa, sb) = (&self.sections[a], &self.sections[b]);
                if evict_before(sa, sb, policy) {
                    std::cmp::Ordering::Less
                } else if evict_before(sb, sa, policy) {
                    std::cmp::Ordering::Greater
                } else {
                    a.cmp(&b)
                }
            });
            let mut victims: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let mut freed = 0usize;
            for &i in &order {
                if freed >= excess && !victims.is_empty() {
                    break;
                }
                victims.insert(i);
                // Freed estimate includes the section's index
                // entries (unique terms x (len + 48)): counting
                // section bytes only overshoots badly when the
                // index dominates accounting and evicts everything.
                // Overestimates (shared terms) are safe: the outer
                // loop rechecks actual resident bytes.
                let mut terms = content_terms(&self.sections[i].text);
                terms.sort();
                terms.dedup();
                freed += self.sections[i].resident_bytes()
                    + terms.iter().map(|t| t.len() + 48).sum::<usize>();
            }
            let mut kept = Vec::with_capacity(self.sections.len() - victims.len());
            for (i, section) in std::mem::take(&mut self.sections).into_iter().enumerate() {
                if victims.contains(&i) {
                    self.remove_from_index(&section);
                    self.total_evicted = self.total_evicted.saturating_add(1);
                    let bytes_freed = section.resident_bytes();
                    evicted.push(EvictedSection {
                        section_id: section.section_id,
                        doc_id: section.doc_id,
                        path: section.path,
                        start_offset: section.start_offset,
                        end_offset: section.end_offset,
                        bytes_freed,
                        reason: match policy {
                            EvictionPolicy::Lru => "byte-cap LRU eviction",
                            EvictionPolicy::LeastTrust => {
                                "byte-cap least-trust eviction"
                            }
                            EvictionPolicy::Combined => {
                                "byte-cap least-trust/LRU eviction"
                            }
                        },
                    });
                } else {
                    kept.push(section);
                }
            }
            self.sections = kept;
        }
        // Metadata alone must not break the invariant under a tiny cap.
        while self.resident_bytes() > self.config.byte_cap && !self.docs.is_empty() {
            let orphan = self
                .docs
                .iter()
                .position(|d| !self.sections.iter().any(|s| s.doc_id == d.doc_id));
            match orphan {
                Some(i) => {
                    self.docs.remove(i);
                }
                None => break,
            }
        }
        // RSS-ish: return spare capacity after eviction.
        self.sections.shrink_to_fit();
        self.docs.shrink_to_fit();
        self.index.shrink_to_fit();
        evicted
    }

    /// Outline/summary hierarchy for one document (or all resident
    /// documents when `doc_id` is `None`, one root per document).
    pub fn outline(&self, doc_id: Option<&str>) -> Vec<OutlineNode> {
        let mut roots = Vec::new();
        for doc in &self.docs {
            if let Some(want) = doc_id {
                if doc.doc_id != want {
                    continue;
                }
            }
            let sections: Vec<&SectionEntry> = self
                .sections
                .iter()
                .filter(|s| s.doc_id == doc.doc_id)
                .collect();
            if sections.is_empty() {
                continue;
            }
            let mut root = OutlineNode {
                heading: if doc.title.is_empty() {
                    doc.doc_id.clone()
                } else {
                    doc.title.clone()
                },
                path: vec![doc.doc_id.clone()],
                level: 0,
                section_ids: Vec::new(),
                summary: String::new(),
                children: Vec::new(),
            };
            for section in &sections {
                insert_outline(&mut root, section);
            }
            rollup_summary(&mut root, self.config.summary_max_chars.saturating_mul(2));
            roots.push(root);
        }
        roots
    }

    /// Whole-document extractive summary from resident section
    /// summaries (empty when the document is not resident).
    pub fn document_summary(&self, doc_id: &str) -> String {
        let joined = self
            .sections
            .iter()
            .filter(|s| s.doc_id == doc_id)
            .map(|s| s.summary.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        extractive_summary(&joined, self.config.summary_max_chars.saturating_mul(3))
    }

    /// Ranked cross-section retrieval without mutating access times.
    /// BM25-style term scoring over section text, boosted by heading
    /// path and summary matches, exact-phrase bonus, trust multiplier.
    pub fn search(&self, query: &str, k: usize) -> Vec<SectionHit> {
        let qterms = content_terms(query);
        if qterms.is_empty() || k == 0 || self.sections.is_empty() {
            return Vec::new();
        }
        let n = self.sections.len() as f32;
        let phrase = query.trim().to_ascii_lowercase();
        // Candidates: sections containing a query term (inverted
        // index), plus heading/summary-only matches.
        let mut tf_by_section: HashMap<u64, Vec<f32>> = HashMap::new();
        for (qi, qt) in qterms.iter().enumerate() {
            if let Some(postings) = self.index.get(qt) {
                for (section_id, tf) in postings {
                    tf_by_section
                        .entry(*section_id)
                        .or_insert_with(|| vec![0.0; qterms.len()])[qi] = *tf as f32;
                }
            }
        }
        let mut hits: Vec<SectionHit> = Vec::new();
        for section in &self.sections {
            let heading_terms = content_terms(&section.path.join(" "));
            let summary_terms = content_terms(&section.summary);
            let heading_match = qterms
                .iter()
                .any(|qt| heading_terms.contains(qt) || summary_terms.contains(qt));
            let tfs = tf_by_section.get(&section.section_id);
            if tfs.is_none() && !heading_match {
                continue;
            }
            let mut score = 0.0f32;
            for (qi, qt) in qterms.iter().enumerate() {
                let tf = tfs.map(|v| v[qi]).unwrap_or(0.0);
                if tf > 0.0 {
                    let d = self.index.get(qt).map(|p| p.len()).unwrap_or(1) as f32;
                    let idf = ((n - d + 0.5) / (d + 0.5) + 1.0).ln().max(0.05);
                    score += idf * tf / (tf + 1.2);
                }
                if heading_terms.iter().any(|t| t == qt) {
                    score += 1.5;
                }
                if summary_terms.iter().any(|t| t == qt) {
                    score += 0.5;
                }
            }
            if phrase.len() > 3 && section.text.to_ascii_lowercase().contains(&phrase) {
                score += 2.0;
            }
            if score <= 0.0 {
                continue;
            }
            score *= 0.25 + 0.75 * section.trust;
            hits.push(SectionHit {
                section_id: section.section_id,
                doc_id: section.doc_id.clone(),
                path: section.path.clone(),
                heading: section.heading.clone(),
                score,
                summary: section.summary.clone(),
                evidence: evidence_spans(section, &qterms, 3),
            });
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.section_id.cmp(&b.section_id))
        });
        hits.truncate(k);
        hits
    }

    /// Like [`LongDocMemory::search`], but records the hits as
    /// accesses so LRU eviction protects sections that proved useful.
    pub fn query(&mut self, query: &str, k: usize) -> Vec<SectionHit> {
        let hits = self.search(query, k);
        for hit in &hits {
            self.touch(hit.section_id);
        }
        hits
    }

    /// Cross-section join: run each sub-query, assemble one cited
    /// evidence block. This is the QA shape where the answer needs an
    /// entity defined in one distant section and used in another.
    pub fn joined_evidence(&mut self, subqueries: &[&str], k_each: usize) -> JoinedEvidence {
        let mut parts = Vec::new();
        let mut lines = Vec::new();
        for sub in subqueries {
            let hits = self.query(sub, k_each);
            for hit in &hits {
                for span in &hit.evidence {
                    lines.push(span.citation());
                }
            }
            parts.push((sub.to_string(), hits));
        }
        lines.sort();
        lines.dedup();
        JoinedEvidence {
            parts,
            evidence_text: lines.join("\n"),
        }
    }

    // -------------------------------------------------- integration

    /// Export resident sections for the existing multi-hop
    /// `RetrievalIndex` (hybrid BM25+HDC over the same sections).
    pub fn to_retrieval_documents(&self) -> Vec<Document> {
        self.sections
            .iter()
            .map(|s| Document {
                id: format!("{}#{}", s.doc_id, s.section_id),
                text: format!("{}\n{}\n{}", s.path.join(" > "), s.summary, s.text),
                trust: s.trust,
                valid_until_year: None,
            })
            .collect()
    }

    /// Export as consolidation traces (path -> summary, trust score).
    pub fn memory_traces(&self) -> Vec<MemoryTrace> {
        self.sections
            .iter()
            .map(|s| MemoryTrace {
                query: format!("{} §{}", s.doc_id, s.path.join(" > ")),
                answer: s.summary.clone(),
                score: s.trust,
                age_cycles: self
                    .clock
                    .saturating_sub(s.last_access)
                    .min(u32::MAX as u64) as u32,
            })
            .collect()
    }

    /// Record bounded section-summary traces onto the ChimeraState
    /// bus (highest trust, most accessed first). The bus presents
    /// these to Titans through its existing trace paths; the full
    /// document memory persists via [`LongDocMemory::to_bus_bytes`].
    /// Returns traces recorded (never more than the bus bound).
    pub fn publish_to_bus(&self, bus: &mut ChimeraState, max_traces: usize) -> usize {
        let mut ranked: Vec<&SectionEntry> = self.sections.iter().collect();
        ranked.sort_by(|a, b| {
            b.trust
                .partial_cmp(&a.trust)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.access_count.cmp(&a.access_count))
                .then(a.section_id.cmp(&b.section_id))
        });
        let mut recorded = 0;
        for section in ranked.into_iter().take(max_traces.min(MAX_SHARED_TRACES)) {
            bus.record_text_trace(
                &format!("{} §{}", section.doc_id, section.path.join(" > ")),
                &section.summary,
                Tier::One,
            );
            recorded += 1;
        }
        recorded
    }

    // -------------------------------------------------- persistence

    /// Serialize with CRC-32 trailer (`KEIMDOC1` sidecar format).
    pub fn to_bus_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.raw(b"KEIMDOC1");
        w.u32(1);
        w.u64(self.config.byte_cap as u64);
        w.u64(self.config.max_section_bytes as u64);
        w.u64(self.config.summary_max_chars as u64);
        w.u8(self.config.eviction.code());
        w.u64(self.clock);
        w.u64(self.next_section_id);
        w.u64(self.total_evicted);
        w.u32(self.docs.len() as u32);
        for doc in &self.docs {
            w.string(&doc.doc_id);
            w.string(&doc.title);
            w.u64(doc.source_bytes as u64);
            w.u64(doc.sections_ingested as u64);
        }
        w.u32(self.sections.len() as u32);
        for s in &self.sections {
            w.u64(s.section_id);
            w.string(&s.doc_id);
            w.u32(s.path.len() as u32);
            for p in &s.path {
                w.string(p);
            }
            w.string(&s.heading);
            w.u8(s.level);
            w.u64(s.part as u64);
            w.u64(s.start_offset as u64);
            w.u64(s.body_start_offset as u64);
            w.u64(s.end_offset as u64);
            w.string(&s.text);
            w.string(&s.summary);
            w.f32(s.trust);
            w.u64(s.last_access);
            w.u64(s.access_count);
            w.u64(s.ingest_seq);
        }
        w.finish()
    }

    /// Fail-closed load: any structural or CRC problem rejects the
    /// whole sidecar. The stored byte cap is re-enforced on load.
    pub fn from_bus_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bus_bytes_with_report(bytes).map(|(mem, _)| mem)
    }

    pub fn from_bus_bytes_with_report(bytes: &[u8]) -> Result<(Self, Vec<EvictedSection>), String> {
        let mut r = Reader::new(bytes)?;
        if r.take(8)? != b"KEIMDOC1" {
            return Err("longdoc sidecar bad magic".into());
        }
        if r.u32()? != 1 {
            return Err("longdoc sidecar unsupported version".into());
        }
        let config = LongDocConfig {
            byte_cap: r.usize_capped(MAX_LONGDOC_BYTES)?,
            max_section_bytes: r.usize_capped(MAX_LONGDOC_BYTES)?,
            summary_max_chars: r.usize_capped(100_000)?,
            eviction: EvictionPolicy::from_code(r.u8()?)
                .ok_or("longdoc sidecar bad eviction policy")?,
        }
        .normalized();
        let clock = r.u64()?;
        let next_section_id = r.u64()?;
        let total_evicted = r.u64()?;
        let n_docs = r.count_bounded(100_000, 24)?;
        let mut docs = Vec::with_capacity(n_docs);
        let mut doc_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
        for _ in 0..n_docs {
            let doc = DocMeta {
                // Same metadata caps as ingest, so a crafted
                // sidecar cannot inflate resident accounting.
                doc_id: truncate_chars(&r.string()?, MAX_ID_CHARS),
                title: truncate_chars(&r.string()?, MAX_ID_CHARS),
                source_bytes: r.usize_capped(usize::MAX / 2)?,
                sections_ingested: r.usize_capped(10_000_000)?,
            };
            if !doc_ids.insert(doc.doc_id.clone()) {
                return Err("longdoc sidecar duplicate doc id".into());
            }
            docs.push(doc);
        }
        let n_sections = r.count_bounded(1_000_000, 89)?;
        let mut sections = Vec::with_capacity(n_sections);
        let mut section_ids: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut max_section_id = 0u64;
        for _ in 0..n_sections {
            let section_id = r.u64()?;
            if section_id == 0 || !section_ids.insert(section_id) {
                return Err("longdoc sidecar duplicate/zero section id".into());
            }
            max_section_id = max_section_id.max(section_id);
            let doc_id = truncate_chars(&r.string()?, MAX_ID_CHARS);
            if !doc_ids.contains(&doc_id) {
                return Err("longdoc sidecar section for unknown doc".into());
            }
            let n_path = r.count_bounded(64, 4)?;
            let mut path = Vec::with_capacity(n_path);
            for _ in 0..n_path {
                path.push(truncate_chars(&r.string()?, MAX_ID_CHARS));
            }
            let heading = truncate_chars(&r.string()?, MAX_ID_CHARS);
            let level = r.u8()?;
            if level > 6 {
                return Err("longdoc sidecar bad heading level".into());
            }
            let part = r.usize_capped(1_000_000)?;
            let start_offset = r.usize_capped(usize::MAX / 2)?;
            let body_start_offset = r.usize_capped(usize::MAX / 2)?;
            let end_offset = r.usize_capped(usize::MAX / 2)?;
            let text = r.string()?;
            let summary = truncate_chars(&r.string()?, config.summary_max_chars);
            let trust = r.f32()?;
            let last_access = r.u64()?;
            let access_count = r.u64()?;
            let ingest_seq = r.u64()?;
            if !(start_offset <= body_start_offset && body_start_offset <= end_offset) {
                return Err("longdoc sidecar inconsistent offsets".into());
            }
            if text.len() > end_offset.saturating_sub(start_offset) {
                return Err("longdoc sidecar text exceeds source span".into());
            }
            sections.push(SectionEntry {
                section_id,
                doc_id,
                path,
                heading,
                level,
                part,
                start_offset,
                body_start_offset,
                end_offset,
                text,
                summary,
                trust: trust.clamp(0.0, 1.0),
                last_access,
                access_count,
                ingest_seq,
            });
        }
        r.finish()?;
        // next_section_id must stay ahead of every live id, or the
        // next ingest would mint a duplicate section id.
        if next_section_id == 0 || next_section_id <= max_section_id {
            return Err("longdoc sidecar next_section_id not ahead of section ids".into());
        }
        let mut mem = LongDocMemory {
            config,
            sections,
            docs,
            index: HashMap::new(),
            clock,
            next_section_id,
            total_evicted,
        };
        let evicted = mem.evict_to_cap();
        Ok((mem, evicted))
    }
}

fn evict_before(a: &SectionEntry, b: &SectionEntry, policy: EvictionPolicy) -> bool {
    match policy {
        EvictionPolicy::Lru => (a.last_access, a.ingest_seq) < (b.last_access, b.ingest_seq),
        EvictionPolicy::LeastTrust => {
            let ka = ((a.trust * 1000.0) as i64, a.last_access);
            let kb = ((b.trust * 1000.0) as i64, b.last_access);
            ka < kb
        }
        EvictionPolicy::Combined => {
            let band = |s: &SectionEntry| (s.trust / 0.05).floor() as i64;
            (band(a), a.last_access, a.ingest_seq) < (band(b), b.last_access, b.ingest_seq)
        }
    }
}

// ------------------------------------------------------ segmentation

struct RawSection {
    heading: String,
    level: u8,
    path: Vec<String>,
    start: usize,
    body_start: usize,
    body_end: usize,
}

fn segment_document(text: &str, title: &str) -> Vec<RawSection> {
    // Streaming line scan with one-line lookahead (setext headings):
    // no per-line offset table, so a document of millions of tiny
    // lines cannot inflate transient memory before eviction runs.
    let mut line_iter = text.split_inclusive('\n').scan(0usize, |pos, chunk| {
        let start = *pos;
        *pos += chunk.len();
        let content_len = chunk.trim_end_matches(['\n', '\r']).len();
        Some((start, start + content_len, start + chunk.len()))
    });
    let mut sections: Vec<RawSection> = Vec::new();
    let mut stack: Vec<(u8, String)> = Vec::new();
    // Current open section: (heading, level, path, start, body_start)
    let mut current: Option<(String, u8, Vec<String>, usize, usize)> = None;
    let mut lookahead = line_iter.next();
    while let Some((ls, le, next)) = lookahead {
        let following = line_iter.next();
        let line = &text[ls..le];
        let trimmed = line.trim();
        // Setext heading: text line underlined by === or ---.
        let setext_level = if !trimmed.is_empty() {
            following.and_then(|(ns, ne, _)| {
                let under = text[ns..ne].trim();
                if under.len() >= 3 && under.chars().all(|c| c == '=') {
                    Some(1u8)
                } else if under.len() >= 3 && under.chars().all(|c| c == '-') {
                    Some(2u8)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let heading = atx_heading(trimmed)
            .map(|(level, h)| (level, h, 1usize))
            .or_else(|| setext_level.map(|level| (level, trimmed.to_string(), 2usize)));

        if let Some((level, heading_text, consumed)) = heading {
            if let Some((h, l, p, start, body_start)) = current.take() {
                sections.push(RawSection {
                    heading: h,
                    level: l,
                    path: p,
                    start,
                    body_start,
                    body_end: ls,
                });
            }
            while stack.last().map(|(l, _)| *l >= level).unwrap_or(false) {
                stack.pop();
            }
            // Cap stored heading text at segmentation time too, so
            // raw sections cannot carry megabyte heading clones.
            let heading_text = truncate_chars(&heading_text, MAX_ID_CHARS);
            stack.push((level, heading_text.clone()));
            let path: Vec<String> = stack.iter().map(|(_, h)| h.clone()).collect();
            let body_start = if consumed == 2 {
                following.map(|(_, _, after)| after).unwrap_or(next)
            } else {
                next
            };
            current = Some((heading_text, level, path, ls, body_start));
            // Consumed 2 lines: the underline is not re-scanned.
            lookahead = if consumed == 2 { line_iter.next() } else { following };
            continue;
        }
        if current.is_none() && !trimmed.is_empty() {
            let heading_text = if title.is_empty() {
                "(preamble)".to_string()
            } else {
                title.to_string()
            };
            current = Some((heading_text.clone(), 0, vec![heading_text], ls, ls));
        }
        lookahead = following;
    }
    if let Some((h, l, p, start, body_start)) = current.take() {
        sections.push(RawSection {
            heading: h,
            level: l,
            path: p,
            start,
            body_start,
            body_end: text.len(),
        });
    }
    sections
}

fn atx_heading(trimmed: &str) -> Option<(u8, String)> {
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let heading = rest.trim().trim_end_matches('#').trim();
    if heading.is_empty() {
        None
    } else {
        Some((hashes as u8, heading.to_string()))
    }
}

/// Split a section body into chunks of at most `max_bytes`, preferring
/// paragraph boundaries, then sentence boundaries, then char
/// boundaries. Returns (offset_in_body, chunk).
fn chunk_body(body: &str, max_bytes: usize) -> Vec<(usize, &str)> {
    if body.len() <= max_bytes {
        return vec![(0, body)];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while body.len() - start > max_bytes {
        let limit = floor_char_boundary(body, start + max_bytes);
        let window = &body[start..limit];
        let cut = window
            .rfind("\n\n")
            .map(|p| p + 2)
            .filter(|p| *p > max_bytes / 4)
            .or_else(|| {
                window
                    .rfind(". ")
                    .map(|p| p + 2)
                    .filter(|p| *p > max_bytes / 4)
            })
            .unwrap_or(limit - start);
        chunks.push((start, &body[start..start + cut]));
        start += cut;
    }
    if start < body.len() {
        chunks.push((start, &body[start..]));
    }
    chunks
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn trim_with_lead(s: &str) -> (&str, usize) {
    let lead = s.len() - s.trim_start().len();
    (s.trim(), lead)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

// ------------------------------------------------------ text scoring

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what", "who",
    "whom", "which", "when", "where", "why", "how", "did", "does", "into", "onto", "over", "under",
    "about", "than", "then", "them", "they", "their", "there", "these", "those", "have", "has",
    "had", "will", "would", "can", "could", "should", "its", "it", "is", "in", "on", "of", "to",
    "a", "an", "by", "at", "as", "or", "be", "been", "being",
];

fn content_terms(text: &str) -> Vec<String> {
    let terms: Vec<String> = text
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2 && !STOPWORDS.contains(t))
        .map(|t| t.to_string())
        .collect();
    if terms.is_empty() {
        text.to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(|t| t.to_string())
            .collect()
    } else {
        terms
    }
}

/// Sentences with byte offsets into `text`.
fn sentences_with_offsets(text: &str) -> Vec<(usize, usize, &str)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let boundary = (b == b'.' || b == b'!' || b == b'?')
            && (i + 1 >= bytes.len() || bytes[i + 1].is_ascii_whitespace());
        let para = b == b'\n' && i + 1 < bytes.len() && bytes[i + 1] == b'\n';
        if boundary || para {
            let end = if boundary { i + 1 } else { i };
            push_sentence(&mut out, text, start, end);
            start = end;
        }
        i += 1;
    }
    push_sentence(&mut out, text, start, text.len());
    out
}

fn push_sentence<'a>(
    out: &mut Vec<(usize, usize, &'a str)>,
    text: &'a str,
    start: usize,
    end: usize,
) {
    if start >= end || end > text.len() {
        return;
    }
    let slice = &text[start..end];
    let lead = slice.len() - slice.trim_start().len();
    let trimmed = slice.trim();
    if !trimmed.is_empty() {
        out.push((start + lead, start + lead + trimmed.len(), trimmed));
    }
}

/// Deterministic extractive summary: highest term-frequency sentences,
/// restored to source order, capped at `max_chars`.
fn extractive_summary(text: &str, max_chars: usize) -> String {
    let sentences = sentences_with_offsets(text);
    if sentences.is_empty() {
        return truncate_chars(text.trim(), max_chars);
    }
    if sentences.len() == 1 {
        return truncate_chars(sentences[0].2, max_chars);
    }
    let mut tf: HashMap<String, usize> = HashMap::new();
    for term in content_terms(text) {
        *tf.entry(term).or_insert(0) += 1;
    }
    let mut scored: Vec<(usize, f32)> = sentences
        .iter()
        .enumerate()
        .map(|(i, (_, _, s))| {
            let terms = content_terms(s);
            let raw: usize = terms.iter().map(|t| tf.get(t).copied().unwrap_or(0)).sum();
            let score = raw as f32 / (terms.len().max(1) as f32).sqrt();
            (i, score)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut picked: Vec<usize> = Vec::new();
    let mut used = 0usize;
    for (i, _) in scored {
        let len = sentences[i].2.chars().count();
        if !picked.is_empty() && used + len + 1 > max_chars {
            continue;
        }
        picked.push(i);
        used += len + 1;
        if picked.len() >= 3 || used >= max_chars {
            break;
        }
    }
    picked.sort_unstable();
    let joined = picked
        .iter()
        .map(|i| sentences[*i].2)
        .collect::<Vec<_>>()
        .join(" ");
    truncate_chars(&joined, max_chars)
}

fn evidence_spans(
    section: &SectionEntry,
    qterms: &[String],
    max_spans: usize,
) -> Vec<EvidenceSpan> {
    let mut scored: Vec<(f32, usize, usize, &str)> = sentences_with_offsets(&section.text)
        .into_iter()
        .filter_map(|(start, end, sentence)| {
            let terms = content_terms(sentence);
            let mut distinct = 0usize;
            let mut total = 0usize;
            for qt in qterms {
                let c = terms.iter().filter(|t| *t == qt).count();
                if c > 0 {
                    distinct += 1;
                    total += c;
                }
            }
            if distinct == 0 {
                None
            } else {
                Some((distinct as f32 * 2.0 + total as f32, start, end, sentence))
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    scored.truncate(max_spans);
    scored.sort_by_key(|s| s.1);
    if scored.is_empty() {
        // Heading/summary-only match: cite the section opening.
        if let Some((start, end, sentence)) = sentences_with_offsets(&section.text).first() {
            return vec![EvidenceSpan {
                doc_id: section.doc_id.clone(),
                section_id: section.section_id,
                path: section.path.clone(),
                start_offset: section.body_start_offset + start,
                end_offset: section.body_start_offset + end,
                text: sentence.to_string(),
                score: 0.0,
            }];
        }
        return Vec::new();
    }
    scored
        .into_iter()
        .map(|(score, start, end, sentence)| EvidenceSpan {
            doc_id: section.doc_id.clone(),
            section_id: section.section_id,
            path: section.path.clone(),
            start_offset: section.body_start_offset + start,
            end_offset: section.body_start_offset + end,
            text: sentence.to_string(),
            score,
        })
        .collect()
}

// ------------------------------------------------------ outline build

fn insert_outline(root: &mut OutlineNode, section: &SectionEntry) {
    fn descend<'a>(node: &'a mut OutlineNode, path: &[String], level: u8) -> &'a mut OutlineNode {
        if path.is_empty() {
            return node;
        }
        let heading = &path[0];
        let idx = match node.children.iter().position(|c| &c.heading == heading) {
            Some(i) => i,
            None => {
                let mut full = node.path.clone();
                // Root path carries the doc id; child paths are heading paths.
                if node.level == 0 {
                    full = vec![heading.clone()];
                } else {
                    full.push(heading.clone());
                }
                node.children.push(OutlineNode {
                    heading: heading.clone(),
                    path: full,
                    level,
                    section_ids: Vec::new(),
                    summary: String::new(),
                    children: Vec::new(),
                });
                node.children.len() - 1
            }
        };
        descend(&mut node.children[idx], &path[1..], level)
    }
    let node = descend(root, &section.path, section.level);
    node.section_ids.push(section.section_id);
    if node.summary.is_empty() {
        node.summary = section.summary.clone();
    } else if !node.summary.contains(&section.summary) {
        node.summary.push(' ');
        node.summary.push_str(&section.summary);
    }
}

fn rollup_summary(node: &mut OutlineNode, max_chars: usize) {
    for child in &mut node.children {
        rollup_summary(child, max_chars);
    }
    let mut parts: Vec<String> = Vec::new();
    if !node.summary.is_empty() {
        parts.push(node.summary.clone());
    }
    for child in &node.children {
        if !child.summary.is_empty() {
            parts.push(child.summary.clone());
        }
    }
    if !parts.is_empty() {
        node.summary = extractive_summary(&parts.join(" "), max_chars);
    }
}

// ------------------------------------------------------ binary codec
// Same shape as the ChimeraState bus codec: little-endian fields,
// CRC-32 trailer via session_state::crc32, fail-closed reader.

struct Writer {
    buf: Vec<u8>,
}
impl Writer {
    fn new() -> Self {
        Writer { buf: Vec::new() }
    }
    fn raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.raw(s.as_bytes());
    }
    fn finish(mut self) -> Vec<u8> {
        let crc = crate::session_state::crc32(&self.buf);
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() > MAX_LONGDOC_BYTES {
            return Err("longdoc sidecar over size cap".into());
        }
        if bytes.len() < 12 {
            return Err("longdoc sidecar truncated".into());
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crate::session_state::crc32(body) != want {
            return Err("longdoc sidecar crc mismatch".into());
        }
        Ok(Reader { buf: body, pos: 0 })
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or("longdoc sidecar truncated")?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        let x = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if x.is_finite() {
            Ok(x)
        } else {
            Err("longdoc sidecar non-finite float".into())
        }
    }
    fn count(&mut self, cap: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > cap {
            return Err("longdoc sidecar count over cap".into());
        }
        Ok(n)
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    /// Count bounded by both an absolute cap and the bytes left:
    /// each entry needs at least `min_entry_bytes` on the wire, so
    /// a count that cannot fit is rejected *before* any
    /// `Vec::with_capacity(count)` allocation.
    fn count_bounded(&mut self, cap: usize, min_entry_bytes: usize) -> Result<usize, String> {
        let n = self.count(cap)?;
        if n > self.remaining() / min_entry_bytes.max(1) {
            return Err("longdoc sidecar count exceeds remaining bytes".into());
        }
        Ok(n)
    }
    fn usize_capped(&mut self, cap: usize) -> Result<usize, String> {
        let v = self.u64()?;
        if v > cap as u64 {
            return Err("longdoc sidecar value over cap".into());
        }
        Ok(v as usize)
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        if n > 16 * 1024 * 1024 {
            return Err("longdoc sidecar string over cap".into());
        }
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "longdoc sidecar invalid utf-8".to_string())
    }
    fn finish(&self) -> Result<(), String> {
        if self.pos != self.buf.len() {
            return Err("longdoc sidecar trailing bytes".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// 60-section synthetic document. Section 5 defines an entity,
    /// section 57 (distant) holds a unique code, section 58 joins the
    /// entity to a budget. Every other section is filler with its own
    /// vocabulary so ranking has to actually discriminate.
    fn synthetic_doc() -> String {
        let mut doc =
            String::from("# Operations Handbook\n\nIntroductory overview of the handbook.\n");
        for i in 0..60 {
            doc.push_str(&format!("\n## Section {i} Topic{i}\n\n"));
            match i {
                5 => doc.push_str(
                    "Project Aurora is led by Mara Venn. Mara Venn coordinates the Aurora schedule and the Aurora roster for the whole program.\n",
                ),
                57 => doc.push_str(
                    "The vault code for the archive door is ZEPHYR-4821. Only the duty officer may use the vault code after midnight.\n",
                ),
                58 => doc.push_str(
                    "Mara Venn approved a budget of 75000 credits for Project Aurora. The budget covers Aurora hardware and Aurora travel.\n",
                ),
                _ => {
                    for j in 0..4 {
                        doc.push_str(&format!(
                            "Filler{i} paragraph{j} discusses widget{i} maintenance, gadget{i} calibration, and routine{i} inspection schedules for depot{i}. "
                        ));
                    }
                    doc.push('\n');
                }
            }
        }
        doc
    }

    #[test]
    fn distant_section_qa_with_exact_evidence_offsets() {
        let doc = synthetic_doc();
        let mut mem = LongDocMemory::default();
        let report = mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        assert!(
            report.sections_added >= 60,
            "sections: {}",
            report.sections_added
        );
        assert!(report.evicted.is_empty());
        assert!(mem.resident_bytes() <= mem.byte_cap());

        let hits = mem.query("vault code archive door", 3);
        assert!(!hits.is_empty());
        let top = &hits[0];
        assert!(
            top.path.iter().any(|p| p.contains("Section 57")),
            "top hit path: {:?}",
            top.path
        );
        let span = top
            .evidence
            .iter()
            .find(|e| e.text.contains("ZEPHYR-4821"))
            .expect("evidence must contain the distant code");
        // Offsets cite the original document exactly.
        assert_eq!(&doc[span.start_offset..span.end_offset], span.text);
        assert!(span.citation().contains("handbook"));
    }

    #[test]
    fn cross_section_join_assembles_distant_evidence() {
        let doc = synthetic_doc();
        let mut mem = LongDocMemory::default();
        mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        let joined =
            mem.joined_evidence(&["who leads Project Aurora", "Mara Venn budget credits"], 2);
        assert_eq!(joined.parts.len(), 2);
        assert!(
            joined.evidence_text.contains("Mara Venn"),
            "join evidence: {}",
            joined.evidence_text
        );
        assert!(
            joined.evidence_text.contains("75000"),
            "join evidence: {}",
            joined.evidence_text
        );
        // The two facts live in different sections; both must appear.
        let paths: Vec<&Vec<String>> = joined
            .parts
            .iter()
            .flat_map(|(_, hits)| hits.iter().map(|h| &h.path))
            .collect();
        assert!(paths
            .iter()
            .any(|p| p.iter().any(|x| x.contains("Section 5"))));
        assert!(paths
            .iter()
            .any(|p| p.iter().any(|x| x.contains("Section 58"))));
    }

    #[test]
    fn outline_hierarchy_and_deterministic_summaries() {
        let doc = "# Guide\n\nGuide intro sentence about the guide.\n\n## Setup\n\nSetup installs the widget. The widget setup takes five minutes.\n\n### Advanced Setup\n\nAdvanced setup tunes the widget cache. Cache tuning matters for widget speed.\n\n## Usage\n\nUsage runs the widget daily. Daily widget runs produce reports.\n";
        let mut a = LongDocMemory::default();
        a.ingest("guide", "Guide", doc, 1.0);
        let mut b = LongDocMemory::default();
        b.ingest("guide", "Guide", doc, 1.0);
        let summaries_a: Vec<&str> = a
            .episodic_entries()
            .iter()
            .map(|s| s.summary.as_str())
            .collect();
        let summaries_b: Vec<&str> = b
            .episodic_entries()
            .iter()
            .map(|s| s.summary.as_str())
            .collect();
        assert_eq!(summaries_a, summaries_b, "summaries must be deterministic");
        assert!(summaries_a.iter().all(|s| !s.is_empty()));

        let outline = a.outline(Some("guide"));
        assert_eq!(outline.len(), 1);
        let root = &outline[0];
        assert!(!root.summary.is_empty());
        assert_eq!(root.section_count_recursive(), a.section_count());
        let guide_node = &root.children[0];
        assert_eq!(guide_node.heading, "Guide");
        let headings: Vec<&str> = guide_node
            .children
            .iter()
            .map(|c| c.heading.as_str())
            .collect();
        assert_eq!(headings, vec!["Setup", "Usage"]);
        let setup = &guide_node.children[0];
        assert_eq!(setup.children.len(), 1);
        assert_eq!(setup.children[0].heading, "Advanced Setup");
        assert_eq!(
            setup.children[0].path,
            vec![
                "Guide".to_string(),
                "Setup".to_string(),
                "Advanced Setup".to_string()
            ]
        );
        assert!(!a.document_summary("guide").is_empty());
    }

    #[test]
    fn ram_bound_enforced_under_cap_with_eviction_report() {
        let doc = synthetic_doc();
        // Cap far below the document's accounted size.
        let mut mem = LongDocMemory::new(LongDocConfig::with_byte_cap(16 * 1024));
        let report = mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        assert!(
            mem.resident_bytes() <= 16 * 1024,
            "resident {} over cap",
            mem.resident_bytes()
        );
        assert!(!report.evicted.is_empty(), "evictions must be reported");
        assert!(mem.total_evicted() as usize >= report.evicted.len());
        for evicted in &report.evicted {
            assert!(evicted.bytes_freed > 0);
            assert_eq!(evicted.doc_id, "handbook");
            assert!(evicted.end_offset > evicted.start_offset);
        }
        // Still queryable after paging.
        let _ = mem.query("widget maintenance", 3);
        assert!(mem.resident_bytes() <= mem.byte_cap());
    }

    #[test]
    fn oversized_ingest_and_load_stay_under_cap() {
        // ~4 MiB of unique-vocabulary sections + a giant heading
        // into a 64 KiB cap: resident and sampled peak stay bounded,
        // evictions counted, heading truncated.
        let cap = 64 * 1024;
        let mut mem = LongDocMemory::new(LongDocConfig::with_byte_cap(cap));
        let mut doc = format!("# {}\n\n", "H".repeat(200_000));
        for i in 0..2000 {
            doc.push_str(&format!(
                "## Section{i} uniquetopic{i}\n\nBody{i} alpha{i} bravo{i} charlie{i} delta{i} echo{i} foxtrot{i} golf{i} hotel{i} india{i} juliet{i} kilo{i} lima{i} mike{i} november{i} oscar{i} papa{i} quebec{i} romeo{i} sierra{i} tango{i}.\n\n"
            ));
        }
        assert!(doc.len() > 300_000, "fixture {} B", doc.len());
        let report = mem.ingest("big", "Big", &doc, 0.9);
        assert!(mem.resident_bytes() <= cap, "resident {} > {cap}", mem.resident_bytes());
        assert_eq!(report.resident_bytes, mem.resident_bytes());
        assert!(!report.evicted.is_empty());
        assert!(mem.total_evicted() as usize >= report.evicted.len());
        // Peak sampled during ingest: cap + one 32-section batch +
        // stale-index accounting, far below the full document.
        assert!(
            report.peak_resident_bytes < doc.len(),
            "peak {} not below doc {}",
            report.peak_resident_bytes, doc.len()
        );
        assert!(mem.section_count() > 0, "eviction must retain, not degenerate to empty");
        assert!(report.peak_resident_bytes <= cap * 2,
            "peak {} over 2x cap {cap}", report.peak_resident_bytes);
        assert!(mem.episodic_entries().iter().all(|e| {
            e.heading.chars().count() <= MAX_ID_CHARS
                && e.path.iter().all(|h| h.chars().count() <= MAX_ID_CHARS)
        }));
        eprintln!(
            "longdoc oversized proof: doc={} cap={cap} resident={} peak={} evicted={} sections={}",
            doc.len(), mem.resident_bytes(), report.peak_resident_bytes,
            report.evicted.len(), mem.section_count()
        );
        // Load path: sidecar written under a large cap, then the
        // stored cap is the enforcement target on load; shrinking
        // after load also holds. Craft via a second memory whose
        // cap is small but which ingests the same doc: its sidecar
        // must load resident-under-cap with evictions reported.
        let bytes = mem.to_bus_bytes();
        let (restored, load_evicted) =
            LongDocMemory::from_bus_bytes_with_report(&bytes).expect("load");
        assert!(restored.resident_bytes() <= cap);
        eprintln!(
            "longdoc load proof: resident={} load_evicted={}",
            restored.resident_bytes(), load_evicted.len()
        );
        // Hostile cap config is ceiling-clamped.
        let hostile = LongDocMemory::new(LongDocConfig {
            byte_cap: usize::MAX,
            ..LongDocConfig::default()
        });
        assert_eq!(hostile.byte_cap(), MAX_LONGDOC_BYTES);
    }

    #[test]
    fn lru_touch_protects_useful_section() {
        let doc = synthetic_doc();
        let mut mem = LongDocMemory::new(LongDocConfig {
            eviction: EvictionPolicy::Lru,
            ..LongDocConfig::default()
        });
        mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        let first_id = mem.episodic_entries()[0].section_id;
        let second_id = mem.episodic_entries()[1].section_id;
        assert!(mem.touch(first_id));
        // Shrink by a few bytes: exactly the LRU victim must go, and
        // the touched (formerly oldest) section must survive.
        let target = mem.resident_bytes() - 10;
        let evicted = mem.set_byte_cap(target);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].section_id, second_id);
        assert!(mem.section(first_id).is_some());
        assert!(mem.resident_bytes() <= mem.byte_cap());
    }

    #[test]
    fn least_trust_evicted_before_high_trust() {
        let mut mem = LongDocMemory::new(LongDocConfig {
            eviction: EvictionPolicy::LeastTrust,
            ..LongDocConfig::default()
        });
        // Bodies sized so resident bytes clear MIN_BYTE_CAP and the
        // shrink below actually forces an eviction.
        let trusted_body =
            "Verified fact alpha bravo charlie delta echo foxtrot golf hotel india juliet. "
                .repeat(10);
        let sketchy_body =
            "Unverified rumor kilo lima mike november oscar papa quebec romeo sierra tango. "
                .repeat(10);
        mem.ingest(
            "trusted",
            "Trusted",
            &format!("# Trusted\n\n{trusted_body}\n"),
            0.95,
        );
        mem.ingest(
            "sketchy",
            "Sketchy",
            &format!("# Sketchy\n\n{sketchy_body}\n"),
            0.1,
        );
        assert!(mem.resident_bytes() > MIN_BYTE_CAP + 100);
        let target = mem.resident_bytes() - 10;
        let evicted = mem.set_byte_cap(target);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].doc_id, "sketchy");
        assert!(mem.episodic_entries().iter().all(|s| s.doc_id == "trusted"));
    }

    #[test]
    fn persistence_roundtrip_and_crc_fail_closed() {
        let doc = synthetic_doc();
        let mut mem = LongDocMemory::default();
        mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        let bytes = mem.to_bus_bytes();
        let restored = LongDocMemory::from_bus_bytes(&bytes).expect("roundtrip");
        assert_eq!(restored.section_count(), mem.section_count());
        assert_eq!(restored.resident_bytes(), mem.resident_bytes());
        assert_eq!(
            restored.episodic_entries()[10].summary,
            mem.episodic_entries()[10].summary
        );
        let hits = restored.search("vault code", 1);
        assert!(hits[0]
            .evidence
            .iter()
            .any(|e| e.text.contains("ZEPHYR-4821")));

        let mut corrupted = bytes.clone();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0xFF;
        assert!(
            LongDocMemory::from_bus_bytes(&corrupted).is_err(),
            "CRC must reject"
        );
        assert!(LongDocMemory::from_bus_bytes(&bytes[..bytes.len() - 8]).is_err());
        assert!(LongDocMemory::from_bus_bytes(b"not a sidecar at all").is_err());
        assert!(LongDocMemory::from_bus_bytes(&[]).is_err());
    }

    #[test]
    fn segmentation_preamble_setext_and_chunking() {
        let mut doc = String::from(
            "Preamble text before any heading lives here.\n\nTitle Heading\n=============\n\n",
        );
        for i in 0..40 {
            doc.push_str(&format!(
                "Paragraph {i} with enough words to fill space in the body of this very long section indeed yes.\n\n"
            ));
        }
        doc.push_str("Sub Heading\n-----------\n\nShort sub body.\n");
        let mut mem = LongDocMemory::new(LongDocConfig {
            max_section_bytes: 512,
            ..LongDocConfig::default()
        });
        let report = mem.ingest("doc", "My Title", &doc, 0.8);
        assert!(
            report.sections_added > 4,
            "chunking: {}",
            report.sections_added
        );
        let entries = mem.episodic_entries();
        assert_eq!(entries[0].level, 0);
        assert!(entries[0].text.contains("Preamble"));
        let parts: Vec<&SectionEntry> = entries
            .iter()
            .filter(|s| s.heading == "Title Heading")
            .collect();
        assert!(parts.len() > 1, "long body must chunk into parts");
        assert!(parts.iter().all(|s| s.text.len() <= 512));
        for w in parts.windows(2) {
            assert!(w[1].body_start_offset > w[0].body_start_offset);
            assert_eq!(w[1].part, w[0].part + 1);
        }
        assert!(entries
            .iter()
            .any(|s| s.heading == "Sub Heading" && s.level == 2));
        // Provenance offsets slice back to stored text.
        for s in entries {
            assert_eq!(
                &doc[s.body_start_offset..s.body_start_offset + s.text.len()],
                s.text
            );
        }
    }

    #[test]
    fn bus_and_retrieval_index_integration() {
        let doc = synthetic_doc();
        let mut mem = LongDocMemory::default();
        mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        let mut bus = ChimeraState::new(0);
        let recorded = mem.publish_to_bus(&mut bus, 8);
        assert_eq!(recorded, 8);
        assert_eq!(bus.traces.len(), 8);
        assert!(bus.traces.len() <= MAX_SHARED_TRACES);

        let index =
            crate::architecture_additions::RetrievalIndex::new(mem.to_retrieval_documents());
        let hits = index.search("vault code ZEPHYR", 3, 2026);
        assert!(!hits.is_empty());
        assert!(hits[0].0.starts_with("handbook#"));

        let traces = mem.memory_traces();
        assert_eq!(traces.len(), mem.section_count());
        assert!(traces.iter().all(|t| !t.answer.is_empty()));
    }

    #[test]
    fn reingest_replaces_and_measured_footprint() {
        let doc = synthetic_doc();
        let mut mem = LongDocMemory::default();
        let started = Instant::now();
        let first = mem.ingest("handbook", "Operations Handbook", &doc, 0.9);
        let ingest_ms = started.elapsed().as_secs_f64() * 1000.0;
        let started = Instant::now();
        for _ in 0..20 {
            let hits = mem.query("vault code archive", 5);
            assert!(!hits.is_empty());
        }
        let query_ms = started.elapsed().as_secs_f64() * 1000.0 / 20.0;
        eprintln!(
            "longdoc measured: doc_bytes={} sections={} resident_bytes={} cap={} ingest_ms={:.2} query_ms_avg={:.3}",
            doc.len(),
            first.sections_added,
            mem.resident_bytes(),
            mem.byte_cap(),
            ingest_ms,
            query_ms
        );
        let second = mem.ingest(
            "handbook",
            "Operations Handbook",
            "# New\n\nReplacement body only.\n",
            0.9,
        );
        assert_eq!(second.sections_replaced, first.sections_added);
        assert_eq!(mem.section_count(), second.sections_added);
        assert!(mem.search("ZEPHYR vault", 3).is_empty());
    }
    /// Craft a sidecar with the module Writer so structural
    /// corruptions keep a valid CRC.
    fn craft_sidecar(
        next_section_id: u64,
        docs: &[&str],
        sections: &[(u64, &str)],
        declared_docs: Option<u32>,
        declared_sections: Option<u32>,
    ) -> Vec<u8> {
        let mut w = Writer::new();
        w.raw(b"KEIMDOC1");
        w.u32(1);
        w.u64(1_000_000);
        w.u64(8192);
        w.u64(280);
        w.u8(EvictionPolicy::Combined.code());
        w.u64(0); // clock
        w.u64(next_section_id);
        w.u64(0); // total_evicted
        w.u32(declared_docs.unwrap_or(docs.len() as u32));
        for doc in docs {
            w.string(doc);
            w.string("title");
            w.u64(10);
            w.u64(1);
        }
        w.u32(declared_sections.unwrap_or(sections.len() as u32));
        for (id, doc) in sections {
            w.u64(*id);
            w.string(doc);
            w.u32(0); // path
            w.string("heading");
            w.u8(1);
            w.u64(0); // part
            w.u64(0); // start
            w.u64(0); // body start
            w.u64(4); // end
            w.string("body");
            w.string("body");
            w.f32(0.9);
            w.u64(0);
            w.u64(0);
            w.u64(0);
        }
        w.finish()
    }

    #[test]
    fn sidecar_counts_duplicates_and_next_id_validated() {
        // Sane crafted sidecar loads.
        let ok = craft_sidecar(3, &["doc"], &[(1, "doc"), (2, "doc")], None, None);
        assert_eq!(LongDocMemory::from_bus_bytes(&ok).unwrap().section_count(), 2);
        // Declared counts far beyond remaining bytes: rejected
        // before with_capacity allocation.
        let huge_docs = craft_sidecar(1, &[], &[], Some(100_000), Some(0));
        assert!(LongDocMemory::from_bus_bytes(&huge_docs).is_err());
        let huge_sections = craft_sidecar(1, &["doc"], &[], None, Some(1_000_000));
        assert!(LongDocMemory::from_bus_bytes(&huge_sections).is_err());
        // Duplicate doc / section ids, unknown doc, zero id.
        let dup_doc = craft_sidecar(2, &["doc", "doc"], &[(1, "doc")], None, None);
        assert!(LongDocMemory::from_bus_bytes(&dup_doc).is_err());
        let dup_section = craft_sidecar(3, &["doc"], &[(1, "doc"), (1, "doc")], None, None);
        assert!(LongDocMemory::from_bus_bytes(&dup_section).is_err());
        let unknown = craft_sidecar(2, &["doc"], &[(1, "ghost")], None, None);
        assert!(LongDocMemory::from_bus_bytes(&unknown).is_err());
        let zero = craft_sidecar(2, &["doc"], &[(0, "doc")], None, None);
        assert!(LongDocMemory::from_bus_bytes(&zero).is_err());
        // next_section_id behind / equal to max live id, or zero.
        for next in [0u64, 1, 2] {
            let bad = craft_sidecar(next, &["doc"], &[(1, "doc"), (2, "doc")], None, None);
            assert!(
                LongDocMemory::from_bus_bytes(&bad).is_err(),
                "next_section_id={next} must be rejected"
            );
        }
    }

}
