use crate::corpus_semantics::{SemanticIndexBuilder, SemanticLexicon};
use serde::{Deserialize, Serialize};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const FORMAT_VERSION: u32 = 3;
const SEMANTIC_FORMAT_VERSION: u32 = 2;
const LEGACY_FORMAT_VERSION: u32 = 1;
const MAX_SOURCE_FILES: usize = 256;
const MAX_SOURCE_FILE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_CORPUS_BYTES: u64 = 128 * 1024 * 1024;
const MAX_INDEX_RECORDS: usize = 500_000;
const MAX_INDEX_BYTES: u64 = 256 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;
const MAX_SPARSE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_SEMANTIC_BYTES: u64 = crate::corpus_semantics::MAX_FILE_BYTES;
const MAX_DIRECTORY_COUNT: usize = 2_048;
const MAX_DIRECTORY_DEPTH: usize = 10;
const MAX_ENTRIES_PER_DIRECTORY: usize = 8_192;
const MAX_DISCOVERED_SOURCE_FILES: usize = 1_024;
const MAX_TOKEN_BYTES: usize = 64;
const NGRAM_MIN: usize = 1;
const NGRAM_MAX: usize = 4;
const RUN_RECORDS: usize = 8_192;
const MERGE_FAN_IN: usize = 32;
const SPARSE_INTERVAL: usize = 128;
const MAX_QUERY_TOKENS: usize = 160;
const MAX_QUERY_TERMS: usize = 64;
const MAX_POSTINGS_PER_TERM: usize = 1_000;
const MAX_SNIPPET_BYTES: usize = 480;
const DEFAULT_SEARCH_HITS: usize = 12;

const ALLOWED_EXTENSIONS: &[&str] = &[
    "adoc", "bash", "c", "cc", "cfg", "cmake", "conf", "cpp", "cs", "css", "csv", "dart", "diff",
    "edn", "elm", "ex", "exs", "fish", "go", "graphql", "h", "hpp", "hs", "hxx", "hcl", "html",
    "ini", "java", "jl", "js", "json", "jsonc", "jsx", "kt", "lhs", "lua", "md", "mjs", "mod",
    "mts", "php", "pl", "proto", "py", "pyi", "rb", "rs", "rst", "r", "scala", "scss", "sh", "sql",
    "sum", "svelte", "swift", "tf", "toml", "ts", "tsx", "txt", "vue", "xml", "yaml", "yml", "zsh",
];
const ALLOWED_BASENAMES: &[&str] = &[
    "cargo.toml",
    "cmakelists.txt",
    "dockerfile",
    "makefile",
    "readme",
    "readme.md",
];
const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".localloop",
    ".keimkern",
    ".keimkern-corpus-index",
    "node_modules",
    "target",
    "dist",
    "build",
    "vendor",
    "coverage",
    ".next",
    ".nuxt",
    ".cache",
    ".venv",
    "venv",
    "__pycache__",
    ".ssh",
    ".aws",
    ".gnupg",
    ".config",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceFile {
    pub relative_path: String,
    pub bytes: u64,
    pub modified_unix_nanos: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Manifest {
    format_version: u32,
    corpus_root: String,
    sources: Vec<SourceFile>,
    token_count: u64,
    record_count: u64,
    index_bytes: u64,
    index_checksum: String,
    sparse_bytes: u64,
    sparse_checksum: String,
    #[serde(default)]
    semantic_bytes: u64,
    #[serde(default)]
    semantic_checksum: String,
    #[serde(default)]
    semantic_vocabulary_size: u64,
    truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildReport {
    pub index_path: PathBuf,
    pub source_count: usize,
    pub token_count: u64,
    pub record_count: u64,
    pub index_bytes: u64,
    pub semantic_bytes: u64,
    pub semantic_vocabulary_size: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub source_path: String,
    pub byte_offset: u64,
    pub matched_ngram: String,
    pub snippet: String,
    pub semantic_match: bool,
    /// Explainable retrieval components in [0, 1].
    pub exact_score: f32,
    pub lexical_score: f32,
    pub semantic_score: f32,
    pub metadata_score: f32,
    pub fused_score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchReport {
    pub query: String,
    pub hits: Vec<SearchHit>,
    pub distinct_ngrams_checked: usize,
    pub semantic_expansions_checked: usize,
    pub exact_hit_count: usize,
    pub semantic_hit_count: usize,
    pub index_bytes: u64,
}

#[derive(Debug, Clone)]
struct SparseEntry {
    key: String,
    offset: u64,
}

#[derive(Debug)]
pub struct DiskCorpusIndex {
    root: PathBuf,
    directory: PathBuf,
    manifest: Manifest,
    sparse: Vec<SparseEntry>,
    semantic: SemanticLexicon,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct Record {
    key: String,
    source_id: u32,
    offset: u64,
}

impl Ord for Record {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key
            .cmp(&other.key)
            .then_with(|| self.source_id.cmp(&other.source_id))
            .then_with(|| self.offset.cmp(&other.offset))
    }
}

impl PartialOrd for Record {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy)]
struct BuildLimits {
    max_source_files: usize,
    max_source_file_bytes: u64,
    max_corpus_bytes: u64,
    max_index_records: usize,
}

impl Default for BuildLimits {
    fn default() -> Self {
        Self {
            max_source_files: MAX_SOURCE_FILES,
            max_source_file_bytes: MAX_SOURCE_FILE_BYTES,
            max_corpus_bytes: MAX_CORPUS_BYTES,
            max_index_records: MAX_INDEX_RECORDS,
        }
    }
}

struct BuildStage(PathBuf);

impl Drop for BuildStage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl DiskCorpusIndex {
    /// Opens a persisted index and verifies its bounded manifest, data sizes, checksums,
    /// sparse table, safe paths, and source-root containment before any lookup.
    pub fn open(path: &Path) -> Result<Self, String> {
        let directory = checked_index_directory(path)?;
        let manifest_path = directory.join("manifest.json");
        reject_symlink_file(&manifest_path)?;
        let manifest_meta = fs::metadata(&manifest_path)
            .map_err(|error| format!("Could not inspect corpus-index manifest: {error}"))?;
        if !manifest_meta.is_file() || manifest_meta.len() > MAX_MANIFEST_BYTES {
            return Err(
                "Corpus-index manifest is not a regular file or exceeds its size limit.".into(),
            );
        }
        let manifest_bytes = fs::read(&manifest_path)
            .map_err(|error| format!("Could not read corpus-index manifest: {error}"))?;
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| format!("Corpus-index manifest is corrupt: {error}"))?;
        if !(LEGACY_FORMAT_VERSION..=FORMAT_VERSION).contains(&manifest.format_version) {
            return Err(format!(
                "Unsupported corpus-index format version {} (supported versions are {} through {}).",
                manifest.format_version, LEGACY_FORMAT_VERSION, FORMAT_VERSION
            ));
        }
        if manifest.sources.len() > MAX_SOURCE_FILES
            || manifest.record_count > MAX_INDEX_RECORDS as u64
            || manifest.index_bytes > MAX_INDEX_BYTES
            || manifest.sparse_bytes > MAX_SPARSE_BYTES
            || manifest.semantic_bytes > MAX_SEMANTIC_BYTES
            || manifest.semantic_vocabulary_size > crate::corpus_semantics::MAX_VOCABULARY as u64
        {
            return Err("Corpus-index manifest exceeds a supported safety bound.".into());
        }
        let has_semantic_index = manifest.format_version >= SEMANTIC_FORMAT_VERSION;
        if !has_semantic_index
            && (manifest.semantic_bytes != 0
                || manifest.semantic_vocabulary_size != 0
                || !manifest.semantic_checksum.is_empty())
        {
            return Err("Legacy corpus-index manifest contains unexpected semantic data.".into());
        }
        let root_candidate = PathBuf::from(&manifest.corpus_root);
        let root = fs::canonicalize(&root_candidate)
            .map_err(|error| format!("Indexed corpus root is unavailable: {error}"))?;
        if !root.is_dir() || is_system_root(&root) {
            return Err("Indexed corpus root is not an allowed local directory.".into());
        }
        for source in &manifest.sources {
            validate_relative_source_path(&source.relative_path)?;
        }

        let index_file = directory.join("ngrams.tsv");
        let sparse_file = directory.join("sparse.tsv");
        reject_symlink_file(&index_file)?;
        reject_symlink_file(&sparse_file)?;
        let index_meta = fs::metadata(&index_file)
            .map_err(|error| format!("Could not inspect n-gram data file: {error}"))?;
        let sparse_meta = fs::metadata(&sparse_file)
            .map_err(|error| format!("Could not inspect sparse index file: {error}"))?;
        if !index_meta.is_file()
            || !sparse_meta.is_file()
            || index_meta.len() != manifest.index_bytes
            || sparse_meta.len() != manifest.sparse_bytes
            || index_meta.len() > MAX_INDEX_BYTES
            || sparse_meta.len() > MAX_SPARSE_BYTES
        {
            return Err("Corpus-index data size does not match its bounded manifest.".into());
        }
        verify_record_file(&index_file, &manifest)?;
        if checksum_file(&sparse_file)? != manifest.sparse_checksum {
            return Err(
                "Corpus-index checksum mismatch; rebuild the index from its source corpus.".into(),
            );
        }
        let semantic = if has_semantic_index {
            let semantic_file = directory.join("semantic.tsv");
            reject_symlink_file(&semantic_file)?;
            let semantic_meta = fs::metadata(&semantic_file)
                .map_err(|error| format!("Could not inspect semantic index file: {error}"))?;
            if semantic_meta.len() != manifest.semantic_bytes
                || semantic_meta.len() > MAX_SEMANTIC_BYTES
            {
                return Err("Semantic-index data size does not match its bounded manifest.".into());
            }
            if checksum_file(&semantic_file)? != manifest.semantic_checksum {
                return Err(
                    "Semantic-index checksum mismatch; rebuild the index from its source corpus."
                        .into(),
                );
            }
            SemanticLexicon::load(
                File::open(&semantic_file)
                    .map_err(|error| format!("Could not open semantic index file: {error}"))?,
                manifest.semantic_vocabulary_size,
            )?
        } else {
            SemanticLexicon::default()
        };
        let sparse = read_sparse_table(&sparse_file, manifest.record_count, manifest.index_bytes)?;
        validate_index_directory_contents(&directory, has_semantic_index)?;

        Ok(Self {
            root,
            directory,
            manifest,
            sparse,
            semantic,
        })
    }

    pub fn source_count(&self) -> usize {
        self.manifest.sources.len()
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<SearchReport, String> {
        let tokens = tokenize_query(query);
        let terms = query_ngrams(&tokens);
        let limit = limit.clamp(1, DEFAULT_SEARCH_HITS);
        let index_path = self.directory.join("ngrams.tsv");
        let mut found = BTreeMap::<(String, u64), SearchHit>::new();
        for key in &terms {
            for (source_id, offset) in self.lookup_postings(&index_path, key)? {
                if let Some(source) = self.manifest.sources.get(source_id as usize) {
                    let hit = self.read_hit(source, offset, key)?;
                    found
                        .entry((hit.source_path.clone(), hit.byte_offset))
                        .and_modify(|old| {
                            if key.split_whitespace().count()
                                > old.matched_ngram.split_whitespace().count()
                            {
                                old.matched_ngram = hit.matched_ngram.clone();
                            }
                        })
                        .or_insert(hit);
                    if found.len() >= 512 {
                        break;
                    }
                }
            }
            if found.len() >= 512 {
                break;
            }
        }
        let expansions = self.semantic.expand_ngrams(&terms);
        let semantic_expansions_checked = expansions.len();
        for key in expansions {
            for (source_id, offset) in self.lookup_postings(&index_path, &key)? {
                if let Some(source) = self.manifest.sources.get(source_id as usize) {
                    let mut hit = self.read_hit(source, offset, &key)?;
                    hit.semantic_match = true;
                    found
                        .entry((hit.source_path.clone(), hit.byte_offset))
                        .and_modify(|old| {
                            if !old.semantic_match {
                                return;
                            }
                            if key.split_whitespace().count()
                                > old.matched_ngram.split_whitespace().count()
                            {
                                old.matched_ngram = hit.matched_ngram.clone();
                            }
                        })
                        .or_insert(hit);
                    if found.len() >= 512 {
                        break;
                    }
                }
            }
            if found.len() >= 512 {
                break;
            }
        }
        let mut hits = found.into_values().collect::<Vec<_>>();
        for hit in &mut hits {
            score_retrieval_hit(hit, &tokens);
        }
        hits.sort_by(|left, right| {
            right
                .fused_score
                .total_cmp(&left.fused_score)
                .then_with(|| left.source_path.cmp(&right.source_path))
                .then_with(|| left.byte_offset.cmp(&right.byte_offset))
        });
        hits.truncate(limit);
        let exact_hit_count = hits.iter().filter(|hit| !hit.semantic_match).count();
        let semantic_hit_count = hits.len().saturating_sub(exact_hit_count);
        Ok(SearchReport {
            query: query.to_string(),
            hits,
            distinct_ngrams_checked: terms.len(),
            semantic_expansions_checked,
            exact_hit_count,
            semantic_hit_count,
            index_bytes: self.manifest.index_bytes,
        })
    }

    fn lookup_postings(&self, index_path: &Path, key: &str) -> Result<Vec<(u32, u64)>, String> {
        if key.len() > NGRAM_MAX * MAX_TOKEN_BYTES + NGRAM_MAX {
            return Ok(Vec::new());
        }
        let sparse_position = self
            .sparse
            .partition_point(|entry| entry.key.as_str() <= key);
        let start_offset = sparse_position
            .checked_sub(1)
            .and_then(|index| self.sparse.get(index))
            .map_or(0, |entry| entry.offset);
        let file = File::open(index_path)
            .map_err(|error| format!("Could not open n-gram data file: {error}"))?;
        let mut reader = BufReader::new(file);
        reader
            .seek(SeekFrom::Start(start_offset))
            .map_err(|error| format!("Could not seek in n-gram data file: {error}"))?;
        let mut postings = Vec::new();
        let mut line = Vec::new();
        for _ in 0..MAX_POSTINGS_PER_TERM {
            line.clear();
            let read = read_bounded_line(&mut reader, NGRAM_MAX * MAX_TOKEN_BYTES + 64, &mut line)
                .map_err(|error| format!("Could not read n-gram data: {error}"))?;
            if read == 0 {
                break;
            }
            let record = parse_record(&line)?;
            match record.key.as_str().cmp(key) {
                Ordering::Less => continue,
                Ordering::Equal => postings.push((record.source_id, record.offset)),
                Ordering::Greater => break,
            }
        }
        Ok(postings)
    }

    fn read_hit(&self, source: &SourceFile, offset: u64, key: &str) -> Result<SearchHit, String> {
        let relative = validate_relative_source_path(&source.relative_path)?;
        let candidate = self.root.join(relative);
        let metadata = fs::symlink_metadata(&candidate).map_err(|error| {
            format!(
                "Indexed source `{}` is unavailable: {error}",
                source.relative_path
            )
        })?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(format!(
                "Indexed source `{}` is no longer a regular file.",
                source.relative_path
            ));
        }
        let canonical = fs::canonicalize(&candidate)
            .map_err(|error| format!("Could not resolve indexed source: {error}"))?;
        if !canonical.starts_with(&self.root) {
            return Err("Indexed source path resolves outside the selected corpus root.".into());
        }
        let current = fs::metadata(&canonical)
            .map_err(|error| format!("Could not inspect indexed source: {error}"))?;
        if current.len() != source.bytes
            || modified_unix_nanos(&current) != source.modified_unix_nanos
        {
            return Err(format!(
                "Indexed source `{}` changed after indexing; rebuild the corpus index.",
                source.relative_path
            ));
        }
        if offset >= current.len() {
            return Err("Index contains a source offset outside the current file bounds.".into());
        }
        let mut file = File::open(&canonical)
            .map_err(|error| format!("Could not open indexed source: {error}"))?;
        let start = offset.saturating_sub(120);
        file.seek(SeekFrom::Start(start))
            .map_err(|error| format!("Could not seek in indexed source: {error}"))?;
        let mut bytes = vec![0_u8; MAX_SNIPPET_BYTES.min((current.len() - start) as usize)];
        file.read_exact(&mut bytes)
            .map_err(|error| format!("Could not read indexed snippet: {error}"))?;
        Ok(SearchHit {
            source_path: source.relative_path.clone(),
            byte_offset: offset,
            matched_ngram: key.to_string(),
            snippet: String::from_utf8_lossy(&bytes).trim().to_string(),
            semantic_match: false,
            exact_score: 0.0,
            lexical_score: 0.0,
            semantic_score: 0.0,
            metadata_score: 0.0,
            fused_score: 0.0,
        })
    }
}

fn score_retrieval_hit(hit: &mut SearchHit, query_tokens: &[String]) {
    let unique_query = query_tokens
        .iter()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    if unique_query.is_empty() {
        return;
    }
    let passage_tokens = tokenize_query(&hit.snippet);
    let query_len = unique_query.len() as f32;
    let passage_len = passage_tokens.len().max(1) as f32;

    // BM25-style term-frequency saturation with bounded passage-length
    // normalization. Collection-wide IDF is intentionally absent because
    // the current on-disk format stores postings, not document frequencies.
    let k1 = 1.2_f32;
    let b = 0.75_f32;
    let length_norm = 1.0 - b + b * passage_len / 80.0;
    let mut bm25_sum = 0.0_f32;
    for term in &unique_query {
        let tf = passage_tokens
            .iter()
            .filter(|word| word.as_str() == *term)
            .count() as f32;
        if tf > 0.0 {
            bm25_sum += tf * (k1 + 1.0) / (tf + k1 * length_norm);
        }
    }
    hit.lexical_score = (bm25_sum / query_len / 1.6).clamp(0.0, 1.0);

    let path = hit.source_path.to_ascii_lowercase();
    let path_matches = unique_query
        .iter()
        .filter(|term| path.contains(*term))
        .count();
    hit.metadata_score = (path_matches as f32 / query_len).clamp(0.0, 1.0);

    let passage_lower = hit.snippet.to_ascii_lowercase();
    let phrase = query_tokens.join(" ");
    let snippet_start = hit.byte_offset.saturating_sub(120);
    let phrase_matches_offset = passage_lower
        .find(&phrase)
        .is_some_and(|position| snippet_start + position as u64 == hit.byte_offset);
    let phrase_score: f32 = if phrase_matches_offset { 1.0 } else { 0.0 };
    let ngram_score =
        hit.matched_ngram.split_whitespace().count() as f32 / query_tokens.len().max(1) as f32;
    hit.exact_score = phrase_score
        .max(if hit.semantic_match { 0.0 } else { ngram_score })
        .clamp(0.0, 1.0);
    hit.semantic_score = if hit.semantic_match { 0.6 } else { 0.0 };
    hit.fused_score = (0.45 * hit.exact_score
        + 0.25 * hit.lexical_score
        + 0.20 * hit.semantic_score
        + 0.10 * hit.metadata_score)
        .clamp(0.0, 1.0);
}

pub fn build_index(corpus_path: &Path, index_path: &Path) -> Result<BuildReport, String> {
    build_index_with_limits(corpus_path, index_path, BuildLimits::default())
}

fn build_index_with_limits(
    corpus_path: &Path,
    index_path: &Path,
    limits: BuildLimits,
) -> Result<BuildReport, String> {
    let sources = collect_sources(corpus_path, limits)?;
    let parent = index_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = fs::canonicalize(parent).map_err(|error| {
        format!("Index destination parent must exist and be accessible: {error}")
    })?;
    if !parent.is_dir() {
        return Err("Index destination parent must be a directory.".into());
    }
    let name = index_path
        .file_name()
        .filter(|name| !name.is_empty())
        .ok_or_else(|| "Choose a named index directory, not a filesystem root.".to_string())?;
    let destination = parent.join(name);
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let stage_path = parent.join(format!(
        ".keimkern-index-stage-{}-{nonce}",
        std::process::id()
    ));
    let mut stage = BuildStage(stage_path.clone());
    create_private_directory(&stage_path)?;

    let corpus_root = sources.0.clone();
    let source_files = sources.1;
    let mut source_records = Vec::with_capacity(source_files.len());
    let mut runs = Vec::<PathBuf>::new();
    let mut buffer = Vec::<Record>::with_capacity(RUN_RECORDS);
    let mut record_count = 0_usize;
    let mut token_count = 0_u64;
    let mut truncated = sources.2;
    let mut semantic_builder = SemanticIndexBuilder::default();
    for (source_id, relative) in source_files.iter().enumerate() {
        let candidate = corpus_root.join(relative);
        let link_meta = fs::symlink_metadata(&candidate).map_err(|error| {
            format!(
                "Could not inspect corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        if link_meta.file_type().is_symlink() || !link_meta.is_file() {
            return Err(format!(
                "Corpus source `{}` is no longer a regular file.",
                relative.display()
            ));
        }
        let canonical_source = fs::canonicalize(&candidate).map_err(|error| {
            format!(
                "Could not resolve corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        if !canonical_source.starts_with(&corpus_root) {
            return Err("Corpus source path resolves outside the selected corpus root.".into());
        }
        let meta = fs::metadata(&canonical_source).map_err(|error| {
            format!(
                "Could not inspect corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        if meta.len() > limits.max_source_file_bytes {
            return Err(
                "A selected corpus file changed beyond the per-file size bound during indexing."
                    .into(),
            );
        }
        source_records.push(SourceFile {
            relative_path: relative.to_string_lossy().replace('\\', "/"),
            bytes: meta.len(),
            modified_unix_nanos: modified_unix_nanos(&meta),
        });
        let file = File::open(&canonical_source).map_err(|error| {
            format!(
                "Could not open corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut recent = VecDeque::<(String, u64)>::with_capacity(NGRAM_MAX);
        let mut should_stop = false;
        stream_ascii_tokens(&mut reader, |token, offset| {
            semantic_builder.observe(token, &recent);
            token_count = token_count.saturating_add(1);
            recent.push_back((token.to_string(), offset));
            while recent.len() > NGRAM_MAX {
                recent.pop_front();
            }
            for n in NGRAM_MIN..=NGRAM_MAX.min(recent.len()) {
                let from = recent.len() - n;
                let key = recent
                    .iter()
                    .skip(from)
                    .map(|(part, _)| part.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let start = recent.get(from).map_or(offset, |(_, start)| *start);
                buffer.push(Record {
                    key,
                    source_id: source_id as u32,
                    offset: start,
                });
                record_count += 1;
                if buffer.len() >= RUN_RECORDS {
                    let path = stage_path.join(format!("run-{:06}.tsv", runs.len()));
                    flush_run(&path, &mut buffer)?;
                    runs.push(path);
                }
                if record_count >= limits.max_index_records {
                    truncated = true;
                    should_stop = true;
                    return Ok(false);
                }
            }
            Ok(!should_stop)
        })
        .map_err(|error| {
            format!(
                "Could not stream corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        let after = fs::metadata(&canonical_source).map_err(|error| {
            format!(
                "Could not recheck corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        if after.len() != meta.len() || modified_unix_nanos(&after) != modified_unix_nanos(&meta) {
            return Err(format!("Corpus source `{}` changed while it was being indexed; retry after it stops changing.", relative.display()));
        }
        if should_stop {
            break;
        }
    }
    if !buffer.is_empty() {
        let path = stage_path.join(format!("run-{:06}.tsv", runs.len()));
        flush_run(&path, &mut buffer)?;
        runs.push(path);
    }
    let index_file = stage_path.join("ngrams.tsv");
    let sparse_file = stage_path.join("sparse.tsv");
    let semantic_file = stage_path.join("semantic.tsv");
    reduce_run_count(&stage_path, &mut runs)?;
    if runs.is_empty() {
        drop(create_private_file(&index_file)?);
        drop(create_private_file(&sparse_file)?);
    } else {
        merge_runs_to_index(&runs, &index_file, &sparse_file)?;
    }
    for run in runs {
        fs::remove_file(run)
            .map_err(|error| format!("Could not remove completed temporary n-gram run: {error}"))?;
    }
    let index_bytes = fs::metadata(&index_file)
        .map_err(|error| format!("Could not inspect built index: {error}"))?
        .len();
    if index_bytes > MAX_INDEX_BYTES {
        return Err(format!(
            "Built n-gram index exceeds the {}-byte storage limit.",
            MAX_INDEX_BYTES
        ));
    }
    let sparse_bytes = fs::metadata(&sparse_file)
        .map_err(|error| format!("Could not inspect sparse table: {error}"))?
        .len();
    if sparse_bytes > MAX_SPARSE_BYTES {
        return Err("Built sparse table exceeds its storage limit.".into());
    }
    let mut semantic_output = create_private_file(&semantic_file)?;
    semantic_builder.write_to(&mut semantic_output)?;
    semantic_output
        .flush()
        .and_then(|_| semantic_output.sync_all())
        .map_err(|error| format!("Could not persist semantic index: {error}"))?;
    drop(semantic_output);
    let semantic_bytes = fs::metadata(&semantic_file)
        .map_err(|error| format!("Could not inspect semantic index: {error}"))?
        .len();
    if semantic_bytes > MAX_SEMANTIC_BYTES {
        return Err("Built semantic index exceeds its storage limit.".into());
    }
    let semantic_vocabulary_size = semantic_builder.vocabulary_size();
    let manifest = Manifest {
        format_version: FORMAT_VERSION,
        corpus_root: corpus_root.to_string_lossy().into_owned(),
        sources: source_records,
        token_count,
        record_count: record_count as u64,
        index_bytes,
        index_checksum: checksum_file(&index_file)?,
        sparse_bytes,
        sparse_checksum: checksum_file(&sparse_file)?,
        semantic_bytes,
        semantic_checksum: checksum_file(&semantic_file)?,
        semantic_vocabulary_size: semantic_vocabulary_size as u64,
        truncated,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|error| format!("Could not encode corpus-index manifest: {error}"))?;
    if manifest_bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err("Corpus-index manifest exceeds its storage bound.".into());
    }
    let mut manifest_file = create_private_file(&stage_path.join("manifest.json"))?;
    manifest_file
        .write_all(&manifest_bytes)
        .and_then(|_| manifest_file.sync_all())
        .map_err(|error| format!("Could not persist corpus-index manifest: {error}"))?;
    drop(manifest_file);
    File::open(&stage_path)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| format!("Could not sync staged corpus index: {error}"))?;
    replace_index_directory(&stage_path, &destination, &parent, nonce)?;
    // The staging guard points to the old path; after a rename this is harmless.
    stage.0 = stage_path;
    let report = BuildReport {
        index_path: destination,
        source_count: manifest.sources.len(),
        token_count,
        record_count: record_count as u64,
        index_bytes,
        semantic_bytes,
        semantic_vocabulary_size,
        truncated,
    };
    Ok(report)
}

struct CollectedSources(PathBuf, Vec<PathBuf>, bool);

fn collect_sources(path: &Path, limits: BuildLimits) -> Result<CollectedSources, String> {
    let selected_metadata = fs::symlink_metadata(path)
        .map_err(|error| format!("Could not inspect selected corpus source: {error}"))?;
    if selected_metadata.file_type().is_symlink() {
        return Err("Selected corpus source may not be a symlink.".into());
    }
    let canonical = fs::canonicalize(path)
        .map_err(|error| format!("Could not open selected corpus source: {error}"))?;
    let (root, candidates, initially_truncated) = if canonical.is_file() {
        let metadata = fs::symlink_metadata(path)
            .map_err(|error| format!("Could not inspect selected corpus file: {error}"))?;
        if metadata.file_type().is_symlink() {
            return Err("Selected corpus file may not be a symlink.".into());
        }
        let parent = canonical
            .parent()
            .ok_or_else(|| "Corpus file has no parent directory.".to_string())?
            .to_path_buf();
        let name = canonical
            .file_name()
            .ok_or_else(|| "Corpus file has no name.".to_string())?;
        let relative = PathBuf::from(name);
        if !is_allowed_source(&relative) {
            return Err("Selected file type is unsupported or its name looks sensitive; choose plain text, code, or documentation.".into());
        }
        (parent, vec![relative], false)
    } else if canonical.is_dir() {
        if is_system_root(&canonical) {
            return Err("System and filesystem roots are not allowed corpus selections. Choose a specific project or documentation folder.".into());
        }
        let mut pending = vec![(canonical.clone(), 0_usize)];
        let mut files = std::collections::BTreeSet::new();
        let mut directories = 0_usize;
        let mut truncated = false;
        while let Some((directory, depth)) = pending.pop() {
            if directories >= MAX_DIRECTORY_COUNT {
                truncated = true;
                break;
            }
            directories += 1;
            let (entries, entry_limit_reached) = match read_directory_bounded(&directory) {
                Ok(entries) => entries,
                Err(_) => {
                    truncated = true;
                    continue;
                }
            };
            truncated |= entry_limit_reached;
            for entry in entries {
                let name = entry.file_name();
                let name_text = name.to_string_lossy();
                if name_text.starts_with('.') || is_sensitive_component(&name_text) {
                    continue;
                }
                let file_type = match entry.file_type() {
                    Ok(kind) => kind,
                    Err(_) => {
                        truncated = true;
                        continue;
                    }
                };
                if file_type.is_symlink() {
                    continue;
                }
                if file_type.is_dir() {
                    if depth < MAX_DIRECTORY_DEPTH
                        && !IGNORED_DIRS.contains(&name_text.to_ascii_lowercase().as_str())
                    {
                        if pending.len() < MAX_DIRECTORY_COUNT {
                            pending.push((entry.path(), depth + 1));
                        } else {
                            truncated = true;
                        }
                    } else if depth >= MAX_DIRECTORY_DEPTH {
                        truncated = true;
                    }
                    continue;
                }
                if !file_type.is_file() || !is_allowed_source(Path::new(name_text.as_ref())) {
                    continue;
                }
                let relative = entry
                    .path()
                    .strip_prefix(&canonical)
                    .unwrap_or(&entry.path())
                    .to_path_buf();
                files.insert(relative);
                if files.len() > MAX_DISCOVERED_SOURCE_FILES {
                    files.pop_last();
                    truncated = true;
                }
            }
        }
        (canonical, files.into_iter().collect::<Vec<_>>(), truncated)
    } else {
        return Err("Choose an existing regular text file or corpus folder.".into());
    };
    if is_system_root(&root) {
        return Err("System and filesystem roots are not allowed corpus selections.".into());
    }
    let mut selected = Vec::new();
    let mut total_bytes = 0_u64;
    let mut truncated = initially_truncated;
    for relative in candidates {
        if selected.len() >= limits.max_source_files {
            truncated = true;
            break;
        }
        let candidate = root.join(&relative);
        let metadata = fs::symlink_metadata(&candidate).map_err(|error| {
            format!(
                "Could not inspect corpus source `{}`: {error}",
                relative.display()
            )
        })?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            continue;
        }
        if metadata.len() > limits.max_source_file_bytes
            || total_bytes.saturating_add(metadata.len()) > limits.max_corpus_bytes
        {
            truncated = true;
            continue;
        }
        total_bytes = total_bytes.saturating_add(metadata.len());
        selected.push(relative);
    }
    Ok(CollectedSources(root, selected, truncated))
}

fn read_directory_bounded(path: &Path) -> io::Result<(Vec<fs::DirEntry>, bool)> {
    let mut entries = BTreeMap::new();
    let mut truncated = false;
    for entry in fs::read_dir(path)? {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => {
                truncated = true;
                continue;
            }
        };
        let name = entry.file_name();
        if entries.len() < MAX_ENTRIES_PER_DIRECTORY {
            entries.insert(name, entry);
        } else {
            truncated = true;
            if entries
                .last_key_value()
                .is_some_and(|(largest, _)| name.as_os_str() < largest.as_os_str())
            {
                entries.pop_last();
                entries.insert(name, entry);
            }
        }
    }
    Ok((entries.into_values().collect(), truncated))
}

fn is_allowed_source(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if name.starts_with('.') || is_sensitive_component(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    if ALLOWED_BASENAMES.contains(&lower.as_str()) {
        return true;
    }
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ALLOWED_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str())
        })
}

fn is_sensitive_component(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let compact = lower.replace(['-', '_', '.'], "");
    lower == "id_rsa"
        || lower == "id_ed25519"
        || lower == "authorized_keys"
        || lower == "known_hosts"
        || lower == "credentials"
        || lower == "credential"
        || lower == "secrets"
        || lower == "secret"
        || lower.ends_with(".pem")
        || lower.ends_with(".key")
        || lower.contains("privatekey")
        || compact.contains("password")
        || compact.contains("credential")
        || compact.contains("secret")
        || compact.contains("token")
        || compact.contains("apikey")
        || compact.contains("accesstoken")
        || compact.contains("refreshtoken")
}

fn is_system_root(path: &Path) -> bool {
    #[cfg(unix)]
    {
        let path = path.to_string_lossy();
        [
            "/", "/etc", "/proc", "/sys", "/dev", "/usr", "/bin", "/sbin", "/var", "/run", "/opt",
            "/boot", "/lib", "/lib64", "/root",
        ]
        .iter()
        .any(|blocked| {
            path == *blocked || (blocked != &"/" && path.starts_with(&format!("{blocked}/")))
        }) || path == "/home"
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

fn stream_ascii_tokens<R, F>(reader: &mut BufReader<R>, mut on_token: F) -> io::Result<()>
where
    R: Read,
    F: FnMut(&str, u64) -> Result<bool, String>,
{
    let mut absolute = 0_u64;
    let mut token = Vec::<u8>::with_capacity(MAX_TOKEN_BYTES);
    let mut token_start = 0_u64;
    let mut too_long = false;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let consumed = available.len();
        for (index, byte) in available.iter().copied().enumerate() {
            let position = absolute + index as u64;
            if byte.is_ascii_alphanumeric() || byte == b'_' {
                if token.is_empty() && !too_long {
                    token_start = position;
                }
                if token.len() < MAX_TOKEN_BYTES {
                    token.push(byte.to_ascii_lowercase());
                } else {
                    too_long = true;
                }
            } else if !token.is_empty() || too_long {
                if !too_long {
                    let word = std::str::from_utf8(&token).unwrap_or_default();
                    match on_token(word, token_start) {
                        Ok(true) => {}
                        Ok(false) => return Ok(()),
                        Err(error) => return Err(io::Error::other(error)),
                    }
                }
                token.clear();
                too_long = false;
            }
        }
        reader.consume(consumed);
        absolute = absolute.saturating_add(consumed as u64);
    }
    if !token.is_empty() && !too_long {
        let word = std::str::from_utf8(&token).unwrap_or_default();
        if !on_token(word, token_start).map_err(io::Error::other)? {
            return Ok(());
        }
    }
    Ok(())
}

fn flush_run(path: &Path, records: &mut Vec<Record>) -> Result<(), String> {
    records.sort_unstable();
    let mut writer = BufWriter::new(create_private_file(path)?);
    for record in records.iter() {
        write_record(&mut writer, record)?;
    }
    writer
        .flush()
        .and_then(|_| writer.get_ref().sync_all())
        .map_err(|error| format!("Could not flush sorted n-gram run: {error}"))?;
    records.clear();
    Ok(())
}

fn reduce_run_count(stage: &Path, runs: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut generation = 0_usize;
    while runs.len() > MERGE_FAN_IN {
        let mut next = Vec::new();
        for (group_number, group) in runs.chunks(MERGE_FAN_IN).enumerate() {
            let path = stage.join(format!("merge-{generation:03}-{group_number:06}.tsv"));
            merge_run_group(group, &path)?;
            next.push(path);
        }
        for path in runs.drain(..) {
            fs::remove_file(path)
                .map_err(|error| format!("Could not remove merged temporary run: {error}"))?;
        }
        *runs = next;
        generation += 1;
    }
    Ok(())
}

fn merge_run_group(paths: &[PathBuf], destination: &Path) -> Result<(), String> {
    let mut readers = paths
        .iter()
        .map(|path| {
            let file =
                File::open(path).map_err(|error| format!("Could not open n-gram run: {error}"))?;
            Ok(BufReader::with_capacity(16 * 1024, file))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut heap = BinaryHeap::<Reverse<(Record, usize)>>::new();
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(record) = read_record(reader)? {
            heap.push(Reverse((record, index)));
        }
    }
    let mut writer = BufWriter::new(create_private_file(destination)?);
    while let Some(Reverse((record, reader_index))) = heap.pop() {
        write_record(&mut writer, &record)?;
        if let Some(next) = read_record(&mut readers[reader_index])? {
            heap.push(Reverse((next, reader_index)));
        }
    }
    writer
        .flush()
        .and_then(|_| writer.get_ref().sync_all())
        .map_err(|error| format!("Could not flush merged n-gram run: {error}"))
}

fn merge_runs_to_index(
    paths: &[PathBuf],
    index_path: &Path,
    sparse_path: &Path,
) -> Result<(), String> {
    let mut readers = paths
        .iter()
        .map(|path| {
            let file =
                File::open(path).map_err(|error| format!("Could not open n-gram run: {error}"))?;
            Ok(BufReader::with_capacity(16 * 1024, file))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut heap = BinaryHeap::<Reverse<(Record, usize)>>::new();
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(record) = read_record(reader)? {
            heap.push(Reverse((record, index)));
        }
    }
    let mut writer = BufWriter::new(create_private_file(index_path)?);
    let mut sparse_writer = BufWriter::new(create_private_file(sparse_path)?);
    let mut row = 0_u64;
    while let Some(Reverse((record, reader_index))) = heap.pop() {
        if row % SPARSE_INTERVAL as u64 == 0 {
            writeln!(
                sparse_writer,
                "{}\t{}",
                record.key,
                writer
                    .stream_position()
                    .map_err(|error| format!("Could not read index write position: {error}"))?
            )
            .map_err(|error| format!("Could not write sparse corpus index: {error}"))?;
        }
        write_record(&mut writer, &record)?;
        row += 1;
        if let Some(next) = read_record(&mut readers[reader_index])? {
            heap.push(Reverse((next, reader_index)));
        }
    }
    writer
        .flush()
        .and_then(|_| writer.get_ref().sync_all())
        .map_err(|error| format!("Could not flush final n-gram index: {error}"))?;
    sparse_writer
        .flush()
        .and_then(|_| sparse_writer.get_ref().sync_all())
        .map_err(|error| format!("Could not flush sparse corpus index: {error}"))
}

fn write_record(writer: &mut impl Write, record: &Record) -> Result<(), String> {
    writeln!(
        writer,
        "{}\t{}\t{}",
        record.key, record.source_id, record.offset
    )
    .map_err(|error| format!("Could not write n-gram record: {error}"))
}

fn read_record(reader: &mut impl BufRead) -> Result<Option<Record>, String> {
    let mut line = Vec::new();
    let count = read_bounded_line(reader, NGRAM_MAX * MAX_TOKEN_BYTES + 64, &mut line)
        .map_err(|error| format!("Could not read n-gram run: {error}"))?;
    if count == 0 {
        return Ok(None);
    }
    parse_record(&line).map(Some)
}

fn parse_record(line: &[u8]) -> Result<Record, String> {
    if line.len() > NGRAM_MAX * MAX_TOKEN_BYTES + 64 {
        return Err("N-gram record exceeds its maximum encoded length.".into());
    }
    let line = std::str::from_utf8(line)
        .map_err(|_| "N-gram index contains invalid UTF-8 bytes.".to_string())?
        .trim_end_matches('\n');
    let mut fields = line.split('\t');
    let key = fields.next().unwrap_or_default();
    let source_id = fields
        .next()
        .and_then(|field| field.parse::<u32>().ok())
        .ok_or_else(|| "N-gram record has an invalid source id.".to_string())?;
    let offset = fields
        .next()
        .and_then(|field| field.parse::<u64>().ok())
        .ok_or_else(|| "N-gram record has an invalid source offset.".to_string())?;
    if fields.next().is_some() || !valid_ngram_key(key) {
        return Err("N-gram record has an invalid key or extra fields.".into());
    }
    Ok(Record {
        key: key.to_string(),
        source_id,
        offset,
    })
}

fn read_bounded_line(
    reader: &mut impl BufRead,
    maximum_bytes: usize,
    line: &mut Vec<u8>,
) -> io::Result<usize> {
    line.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(line.len());
        }
        let count = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |position| position + 1);
        if line.len().saturating_add(count) > maximum_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "line exceeds its configured byte bound",
            ));
        }
        let reached_newline = available.get(count.saturating_sub(1)) == Some(&b'\n');
        line.extend_from_slice(&available[..count]);
        reader.consume(count);
        if reached_newline {
            return Ok(line.len());
        }
    }
}

fn valid_ngram_key(key: &str) -> bool {
    let words = key.split(' ').collect::<Vec<_>>();
    (NGRAM_MIN..=NGRAM_MAX).contains(&words.len())
        && words.iter().all(|word| {
            !word.is_empty()
                && word.len() <= MAX_TOKEN_BYTES
                && word
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
        })
}

fn tokenize_query(query: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut token = Vec::new();
    let mut too_long = false;
    for byte in query.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            if token.len() < MAX_TOKEN_BYTES {
                token.push(byte.to_ascii_lowercase());
            } else {
                too_long = true;
            }
        } else {
            if !token.is_empty() && !too_long {
                tokens.push(String::from_utf8_lossy(&token).into_owned());
                if tokens.len() >= MAX_QUERY_TOKENS {
                    return tokens;
                }
            }
            token.clear();
            too_long = false;
        }
    }
    if !token.is_empty() && !too_long && tokens.len() < MAX_QUERY_TOKENS {
        tokens.push(String::from_utf8_lossy(&token).into_owned());
    }
    tokens
}

fn query_ngrams(tokens: &[String]) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut terms = Vec::new();
    for n in (NGRAM_MIN..=NGRAM_MAX).rev() {
        for window in tokens.windows(n) {
            let key = window.join(" ");
            if seen.insert(key.clone()) {
                terms.push(key);
                if terms.len() >= MAX_QUERY_TERMS {
                    return terms;
                }
            }
        }
    }
    terms
}

fn read_sparse_table(
    path: &Path,
    record_count: u64,
    index_bytes: u64,
) -> Result<Vec<SparseEntry>, String> {
    let mut reader = BufReader::new(
        File::open(path).map_err(|error| format!("Could not open sparse table: {error}"))?,
    );
    let mut entries = Vec::new();
    let mut line = Vec::new();
    let mut previous_key: Option<String> = None;
    let mut previous_offset = None;
    while reader
        .read_until(b'\n', &mut line)
        .map_err(|error| format!("Could not read sparse table: {error}"))?
        > 0
    {
        if line.len() > NGRAM_MAX * MAX_TOKEN_BYTES + 32 {
            return Err("Sparse-table entry exceeds its size bound.".into());
        }
        let text = std::str::from_utf8(&line)
            .map_err(|_| "Sparse table contains invalid UTF-8 bytes.".to_string())?
            .trim_end_matches('\n');
        let (key, offset_text) = text
            .rsplit_once('\t')
            .ok_or_else(|| "Sparse-table entry is missing its offset.".to_string())?;
        let offset = offset_text
            .parse::<u64>()
            .map_err(|_| "Sparse-table entry has an invalid offset.".to_string())?;
        if !valid_ngram_key(key)
            || offset >= index_bytes
            || previous_offset.is_some_and(|previous| offset <= previous)
            || previous_key
                .as_ref()
                .is_some_and(|previous| key < previous.as_str())
        {
            return Err("Sparse-table ordering or bounds are corrupt.".into());
        }
        entries.push(SparseEntry {
            key: key.to_string(),
            offset,
        });
        previous_key = Some(key.to_string());
        previous_offset = Some(offset);
        line.clear();
        if entries.len() > record_count.div_ceil(SPARSE_INTERVAL as u64) as usize + 1 {
            return Err("Sparse table contains more entries than the manifest allows.".into());
        }
    }
    if record_count == 0 && !entries.is_empty() {
        return Err("Empty n-gram index has a non-empty sparse table.".into());
    }
    Ok(entries)
}

pub fn context_for_query(
    index_path: &Path,
    query: &str,
    max_bytes: usize,
) -> Result<String, String> {
    let index = DiskCorpusIndex::open(index_path)?;
    let report = index.search(query, 6)?;
    if report.hits.is_empty() {
        return Ok(String::new());
    }
    let mut output = String::from(
        "## Ranked local corpus passages (hybrid exact, lexical, semantic, and path signals)\n",
    );
    for hit in report.hits {
        let entry = format!(
            "\n### {} @ byte {} · {} `{}` · rank {:.3}\n{}\n",
            hit.source_path,
            hit.byte_offset,
            if hit.semantic_match {
                "corpus-derived semantic expansion"
            } else {
                "exact phrase"
            },
            hit.matched_ngram,
            hit.fused_score,
            hit.snippet
        );
        if output.len().saturating_add(entry.len()) > max_bytes {
            break;
        }
        output.push_str(&entry);
    }
    output.truncate(valid_utf8_boundary(&output, max_bytes));
    Ok(output)
}

fn valid_utf8_boundary(text: &str, max_bytes: usize) -> usize {
    let mut end = text.len().min(max_bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn validate_relative_source_path(path: &str) -> Result<PathBuf, String> {
    if path.is_empty() || path.contains('\\') {
        return Err("Corpus manifest contains an invalid relative source path.".into());
    }
    let path = Path::new(path);
    if path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(
            "Corpus manifest source path may not be absolute or contain traversal components."
                .into(),
        );
    }
    if path.components().any(|component| {
        component
            .as_os_str()
            .to_str()
            .is_some_and(is_sensitive_component)
    }) {
        return Err("Corpus manifest includes a path classified as sensitive.".into());
    }
    Ok(path.to_path_buf())
}

fn checked_index_directory(path: &Path) -> Result<PathBuf, String> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| format!("Could not inspect corpus-index directory: {error}"))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err("Corpus index must be a real directory, not a symlink or file.".into());
    }
    fs::canonicalize(path)
        .map_err(|error| format!("Could not resolve corpus-index directory: {error}"))
}

fn reject_symlink_file(path: &Path) -> Result<(), String> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| format!("Could not inspect corpus-index file: {error}"))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("Corpus-index data files must be regular files, not symlinks.".into());
    }
    Ok(())
}

fn validate_index_directory_contents(
    directory: &Path,
    has_semantic_index: bool,
) -> Result<(), String> {
    let mut names = fs::read_dir(directory)
        .map_err(|error| format!("Could not inspect corpus-index directory: {error}"))?
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    names.sort();
    let expected = if has_semantic_index {
        vec![
            "manifest.json".to_string(),
            "ngrams.tsv".to_string(),
            "semantic.tsv".to_string(),
            "sparse.tsv".to_string(),
        ]
    } else {
        vec![
            "manifest.json".to_string(),
            "ngrams.tsv".to_string(),
            "sparse.tsv".to_string(),
        ]
    };
    if names != expected {
        return Err("Corpus-index directory contains unexpected files or is incomplete.".into());
    }
    Ok(())
}

fn replace_index_directory(
    stage: &Path,
    destination: &Path,
    parent: &Path,
    nonce: u128,
) -> Result<(), String> {
    let mut backup = None;
    match fs::symlink_metadata(destination) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(
                    "Index destination already exists and is not a real index directory.".into(),
                );
            }
            let old_index = DiskCorpusIndex::open(destination).map_err(|error| {
                format!("Refusing to replace an invalid existing index: {error}")
            })?;
            let has_semantic_index = old_index.manifest.format_version >= SEMANTIC_FORMAT_VERSION;
            drop(old_index);
            validate_index_directory_contents(destination, has_semantic_index)?;
            let backup_path = parent.join(format!(
                ".keimkern-index-backup-{}-{nonce}",
                std::process::id()
            ));
            fs::rename(destination, &backup_path).map_err(|error| {
                format!("Could not stage the previous index for replacement: {error}")
            })?;
            backup = Some(backup_path);
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Could not inspect index destination: {error}")),
    }
    if let Err(error) = fs::rename(stage, destination) {
        if let Some(backup_path) = &backup {
            let _ = fs::rename(backup_path, destination);
        }
        return Err(format!("Could not publish completed corpus index: {error}"));
    }
    if let Some(backup_path) = backup {
        fs::remove_dir_all(&backup_path).map_err(|error| {
            format!(
                "New index was published, but the old verified index could not be removed: {error}"
            )
        })?;
    }
    File::open(parent)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| {
            format!("Index was published but its parent directory could not be synced: {error}")
        })?;
    Ok(())
}

fn create_private_file(path: &Path) -> Result<File, String> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
        .open(path)
        .map_err(|error| format!("Could not create private index file: {error}"))
}

fn create_private_directory(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder
            .create(path)
            .map_err(|error| format!("Could not create private index staging directory: {error}"))
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)
            .map_err(|error| format!("Could not create private index staging directory: {error}"))
    }
}

fn modified_unix_nanos(metadata: &fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

fn checksum_file(path: &Path) -> Result<String, String> {
    let mut reader = BufReader::with_capacity(
        64 * 1024,
        File::open(path)
            .map_err(|error| format!("Could not open file for integrity check: {error}"))?,
    );
    let mut hash = 0xcbf29ce484222325_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|error| format!("Could not read file for integrity check: {error}"))?;
        if count == 0 {
            break;
        }
        for byte in &buffer[..count] {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Ok(format!("{hash:016x}"))
}

fn verify_record_file(path: &Path, manifest: &Manifest) -> Result<(), String> {
    let mut reader = BufReader::with_capacity(
        64 * 1024,
        File::open(path).map_err(|error| format!("Could not open index records: {error}"))?,
    );
    let mut hash = 0xcbf29ce484222325_u64;
    let mut count = 0_u64;
    let mut previous: Option<Record> = None;
    let mut structural_error = None;
    let mut line = Vec::new();
    loop {
        line.clear();
        let bytes = read_bounded_line(&mut reader, NGRAM_MAX * MAX_TOKEN_BYTES + 64, &mut line)
            .map_err(|error| format!("Could not verify index records: {error}"))?;
        if bytes == 0 {
            break;
        }
        for byte in &line {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        count = count.saturating_add(1);
        match parse_record(&line) {
            Ok(record) => {
                let source = manifest.sources.get(record.source_id as usize);
                if source.map_or(true, |source| record.offset >= source.bytes) {
                    structural_error.get_or_insert_with(|| {
                        "N-gram record has a source id or byte offset outside the manifest bounds.".to_string()
                    });
                }
                if previous.as_ref().is_some_and(|prior| prior > &record) {
                    structural_error.get_or_insert_with(|| {
                        "N-gram records are not sorted deterministically.".to_string()
                    });
                }
                previous = Some(record);
            }
            Err(error) => {
                structural_error.get_or_insert(error);
            }
        }
    }
    if format!("{hash:016x}") != manifest.index_checksum {
        return Err(
            "Corpus-index checksum mismatch; rebuild the index from its source corpus.".into(),
        );
    }
    if count != manifest.record_count {
        return Err("N-gram record count does not match the corpus-index manifest.".into());
    }
    if let Some(error) = structural_error {
        return Err(format!("Corpus-index records are corrupt: {error}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "keimkern-corpus-index-{label}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_source(root: &Path) {
        fs::create_dir_all(root.join("docs")).unwrap();
        fs::write(
            root.join("docs/alpha.md"),
            "Other words first. Alpha beta gamma appears here.\n",
        )
        .unwrap();
        fs::write(root.join("docs/beta.txt"), "alpha beta delta\n").unwrap();
    }

    #[test]
    fn builds_deterministic_disk_index_and_exact_lookup() {
        let project = TempDir::new("deterministic");
        let corpus = project.0.join("corpus");
        let index_a = project.0.join("index-a");
        let index_b = project.0.join("index-b");
        make_source(&corpus);
        let first = build_index(&corpus, &index_a).unwrap();
        let second = build_index(&corpus, &index_b).unwrap();
        assert_eq!(first.record_count, second.record_count);
        assert_eq!(
            fs::read(index_a.join("ngrams.tsv")).unwrap(),
            fs::read(index_b.join("ngrams.tsv")).unwrap()
        );
        assert_eq!(
            fs::read(index_a.join("sparse.tsv")).unwrap(),
            fs::read(index_b.join("sparse.tsv")).unwrap()
        );
        assert_eq!(
            fs::read(index_a.join("semantic.tsv")).unwrap(),
            fs::read(index_b.join("semantic.tsv")).unwrap()
        );
        assert_eq!(
            fs::read(index_a.join("manifest.json")).unwrap(),
            fs::read(index_b.join("manifest.json")).unwrap()
        );
        let opened = DiskCorpusIndex::open(&index_a).unwrap();
        let results = opened.search("alpha beta gamma", 8).unwrap();
        assert!(!results.hits.is_empty());
        assert_eq!(results.hits[0].source_path, "docs/alpha.md");
        assert_eq!(
            results.hits[0].byte_offset,
            "Other words first. ".len() as u64
        );
        assert_eq!(results.hits[0].matched_ngram, "alpha beta gamma");
        assert!(!results.hits[0].semantic_match);
        assert!(results.hits[0].exact_score > 0.9);
        assert_eq!(
            results.semantic_hit_count,
            results.hits.iter().filter(|hit| hit.semantic_match).count()
        );
        assert!(results.hits[0].snippet.contains("Alpha beta gamma"));
    }

    #[test]
    fn semantic_expansion_finds_a_corpus_context_neighbor_after_exact_hits() {
        let project = TempDir::new("semantic-search");
        let corpus = project.0.join("corpus");
        fs::create_dir_all(&corpus).unwrap();
        fs::write(
            corpus.join("a.md"),
            "the cat journeys through shared garden paths",
        )
        .unwrap();
        fs::write(
            corpus.join("b.md"),
            "the feline rests through shared garden paths",
        )
        .unwrap();
        let index_path = project.0.join("index");
        let build = build_index(&corpus, &index_path).unwrap();
        assert!(build.semantic_vocabulary_size > 0);
        assert!(build.semantic_bytes > 0);
        let report = DiskCorpusIndex::open(&index_path)
            .unwrap()
            .search("feline journeys", 4)
            .unwrap();
        assert!(report.exact_hit_count > 0);
        assert!(report.semantic_expansions_checked > 0);
        assert!(report
            .hits
            .iter()
            .any(|hit| hit.semantic_match && hit.matched_ngram == "cat journeys"));
    }

    #[test]
    fn unigram_lookup_and_hybrid_rank_preserve_phrase_matches_first() {
        let project = TempDir::new("hybrid-rank");
        let corpus = project.0.join("corpus");
        fs::create_dir_all(&corpus).unwrap();
        fs::write(
            corpus.join("docs.md"),
            "alpha beta occurs as an exact phrase. Alpha is also mentioned elsewhere; beta appears later.",
        )
        .unwrap();
        fs::write(
            corpus.join("other.txt"),
            "alpha is here and beta is separated by many words in a different passage.",
        )
        .unwrap();
        let index_path = project.0.join("index");
        build_index(&corpus, &index_path).unwrap();
        let opened = DiskCorpusIndex::open(&index_path).unwrap();

        let unigram = opened.search("separated", 4).unwrap();
        assert!(!unigram.hits.is_empty());
        assert!(unigram.hits[0].snippet.contains("separated"));

        let ranked = opened.search("alpha beta", 8).unwrap();
        assert!(ranked.hits.len() >= 2, "{ranked:?}");
        assert_eq!(ranked.hits[0].source_path, "docs.md");
        assert!(ranked.hits[0].exact_score > 0.9);
        assert!(ranked.hits[0].fused_score > ranked.hits[1].fused_score);
    }

    #[test]
    fn opens_legacy_version_one_indexes_without_semantic_data() {
        let project = TempDir::new("legacy-index");
        fs::write(
            project.0.join("notes.md"),
            "legacy phrase remains searchable",
        )
        .unwrap();
        let index_path = project.0.join("index");
        build_index(&project.0, &index_path).unwrap();
        fs::remove_file(index_path.join("semantic.tsv")).unwrap();
        let manifest_path = index_path.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        let fields = manifest.as_object_mut().unwrap();
        fields.insert("format_version".into(), serde_json::Value::from(1));
        fields.remove("semantic_bytes");
        fields.remove("semantic_checksum");
        fields.remove("semantic_vocabulary_size");
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let report = DiskCorpusIndex::open(&index_path)
            .unwrap()
            .search("legacy phrase remains", 4)
            .unwrap();
        assert_eq!(report.exact_hit_count, report.hits.len());
        assert_eq!(report.semantic_hit_count, 0);
    }

    #[test]
    fn index_bounds_cap_records_and_report_truncation() {
        let project = TempDir::new("bounds");
        fs::write(
            project.0.join("data.txt"),
            "one two three four five six seven eight nine",
        )
        .unwrap();
        let report = build_index_with_limits(
            &project.0,
            &project.0.join("small-index"),
            BuildLimits {
                max_source_files: 2,
                max_source_file_bytes: 1024,
                max_corpus_bytes: 1024,
                max_index_records: 5,
            },
        )
        .unwrap();
        assert_eq!(report.record_count, 5);
        assert!(report.truncated);
        assert!(report.index_bytes <= MAX_INDEX_BYTES);
        assert!(DiskCorpusIndex::open(&report.index_path).is_ok());
    }

    #[test]
    fn checksum_detects_corrupted_index_data() {
        let project = TempDir::new("corruption");
        fs::write(project.0.join("source.md"), "red green blue yellow").unwrap();
        let index_path = project.0.join("index");
        build_index(&project.0, &index_path).unwrap();
        let mut bytes = fs::read(index_path.join("ngrams.tsv")).unwrap();
        bytes[0] ^= 0x01;
        fs::write(index_path.join("ngrams.tsv"), bytes).unwrap();
        let error = DiskCorpusIndex::open(&index_path).unwrap_err();
        assert!(error.contains("checksum mismatch"));
    }

    #[test]
    fn rejects_manifest_path_traversal_and_sensitive_sources() {
        let project = TempDir::new("path-guard");
        fs::write(project.0.join("safe.md"), "safe corpus text here").unwrap();
        fs::write(project.0.join("passwords.txt"), "dont index secret values").unwrap();
        fs::create_dir_all(project.0.join(".hidden")).unwrap();
        fs::write(project.0.join(".hidden/hidden.txt"), "not indexed at all").unwrap();
        let index_path = project.0.join("index");
        let report = build_index(&project.0, &index_path).unwrap();
        let opened = DiskCorpusIndex::open(&index_path).unwrap();
        assert_eq!(opened.source_count(), 1);
        assert!(report.record_count > 0);
        let mut manifest: Manifest =
            serde_json::from_slice(&fs::read(index_path.join("manifest.json")).unwrap()).unwrap();
        manifest.sources[0].relative_path = "../outside.txt".into();
        fs::write(
            index_path.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(DiskCorpusIndex::open(&index_path)
            .unwrap_err()
            .contains("traversal"));
    }

    #[test]
    fn changed_source_and_system_root_are_rejected() {
        let project = TempDir::new("stale");
        let source = project.0.join("notes.txt");
        fs::write(&source, "alpha beta gamma").unwrap();
        let index_path = project.0.join("index");
        build_index(&source, &index_path).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        fs::write(&source, "changed corpus text").unwrap();
        let error = DiskCorpusIndex::open(&index_path)
            .unwrap()
            .search("alpha beta", 4)
            .unwrap_err();
        assert!(error.contains("changed after indexing"));
        #[cfg(unix)]
        assert!(build_index(Path::new("/"), &project.0.join("system-index")).is_err());
    }

    #[test]
    fn validates_source_offsets_for_a_selected_single_file() {
        let project = TempDir::new("single-file");
        let source = project.0.join("single.md");
        fs::write(&source, "prefix words; exact phrase starts here\n").unwrap();
        let index_path = project.0.join("index");
        build_index(&source, &index_path).unwrap();
        let report = DiskCorpusIndex::open(&index_path)
            .unwrap()
            .search("exact phrase starts", 3)
            .unwrap();
        assert!(report.hits.len() >= 2);
        assert_eq!(report.hits[0].matched_ngram, "exact phrase starts");
        assert_eq!(report.hits[0].source_path, "single.md");
        assert_eq!(report.hits[0].byte_offset, "prefix words; ".len() as u64);
    }
}
