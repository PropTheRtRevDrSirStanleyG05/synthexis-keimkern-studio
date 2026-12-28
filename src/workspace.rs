use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_FILES: usize = 2_500;
pub const MAX_DIRECTORIES: usize = 4_000;
pub const MAX_DEPTH: usize = 12;
pub const MAX_FILE_BYTES: u64 = 256 * 1024;
pub const MAX_READ_BYTES: usize = 64 * 1024;
pub const MAX_CONTEXT_FILE_BYTES: usize = 16 * 1024;
pub const MAX_PROJECT_NOTES_BYTES: usize = 16 * 1024;
pub const PROJECT_NOTES_PATH: &str = ".localloop/assistant_notes.md";
pub const MAX_SEARCH_HITS: usize = 20;
const MAX_PROJECT_NOTES_PROMPT_BYTES: usize = 3 * 1024;
const MAX_INDEX_BYTES: u64 = 48 * 1024 * 1024;
const MAX_CONTEXT_PROMPT_BYTES: usize = 12 * 1024;
const MAX_IMPORTANT_FILE_BYTES: usize = 3 * 1024;
const MAX_FILE_MAP_BYTES: usize = 3 * 1024;
const MAX_CODE_SYMBOL_FILES: usize = 128;
const MAX_CODE_SYMBOL_SCAN_BYTES: usize = 2 * 1024 * 1024;
const MAX_CODE_SYMBOLS: usize = 400;
const MAX_CODE_SYMBOL_MAP_BYTES: usize = 4 * 1024;
const MAX_CODE_REFERENCES: usize = 8_000;
const MAX_MATCHED_SYMBOLS: usize = 12;
const MAX_MATCHED_SYMBOL_BYTES: usize = 1_800;
const MAX_INVENTORY_ENTRIES: usize = 24;
const MAX_INVENTORY_BYTES: usize = 2 * 1024;
const MAX_SYMBOL_SLICE_BYTES: usize = 512;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".localloop",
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
];

const IMPORTANT_FILES: &[&str] = &[
    "README.md",
    "README",
    "Cargo.toml",
    "package.json",
    "pyproject.toml",
    "go.mod",
    "Makefile",
    "CMakeLists.txt",
];

#[derive(Debug, Clone)]
pub struct ProjectSnapshot {
    pub root: PathBuf,
    pub files: Vec<String>,
    pub indexed_bytes: u64,
    pub truncated: bool,
    pub directories_scanned: usize,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub path: String,
    pub line: usize,
    pub score: usize,
    pub snippet: String,
}

#[derive(Debug)]
struct SourceSymbol {
    kind: &'static str,
    name: String,
    qualified_name: String,
    path: String,
    line: usize,
    column: usize,
    end_line: usize,
    end_column: usize,
    start_byte: usize,
    end_byte: usize,
    ast_backed: bool,
    references: usize,
    reference_examples: Vec<String>,
}

#[derive(Debug, Clone)]
struct CodeReference {
    name: String,
    syntax_path: String,
    path: String,
    line: usize,
    column: usize,
}

#[derive(Debug, Default)]
struct CodeSymbolIndex {
    symbols: Vec<SourceSymbol>,
    rust_files_scanned: usize,
    heuristic_files_scanned: usize,
    rust_parse_errors: Vec<(String, String)>,
    references_truncated: bool,
    scan_truncated: bool,
}

pub fn canonical_root(path: &str) -> Result<PathBuf, String> {
    if path.trim().is_empty() {
        return Err("Provide a project folder path.".to_string());
    }
    let root = fs::canonicalize(path)
        .map_err(|error| format!("Could not open project folder: {error}"))?;
    if !root.is_dir() {
        return Err("Project path must be an existing directory.".to_string());
    }
    Ok(root)
}

pub fn scan_project(root: &Path) -> Result<ProjectSnapshot, String> {
    let root = fs::canonicalize(root)
        .map_err(|error| format!("Could not open project folder: {error}"))?;
    if !root.is_dir() {
        return Err("Project path must be an existing directory.".to_string());
    }

    let mut pending = vec![(root.clone(), 0_usize)];
    let mut files = Vec::new();
    let mut indexed_bytes = 0_u64;
    let mut directories_scanned = 0_usize;
    let mut truncated = false;

    while let Some((directory, depth)) = pending.pop() {
        if directories_scanned >= MAX_DIRECTORIES {
            truncated = true;
            break;
        }
        directories_scanned += 1;
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(_) => {
                truncated = true;
                continue;
            }
        };
        let mut entries = entries.filter_map(Result::ok).collect::<Vec<_>>();
        entries.sort_by_key(|entry| entry.file_name());

        for entry in entries {
            let name = entry.file_name();
            let name_text = name.to_string_lossy();
            if is_hidden_or_sensitive_component(&name_text) {
                continue;
            }
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => {
                    truncated = true;
                    continue;
                }
            };
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                if depth < MAX_DEPTH && !IGNORED_DIRS.contains(&name_text.as_ref()) {
                    pending.push((entry.path(), depth + 1));
                } else if depth >= MAX_DEPTH {
                    truncated = true;
                }
                continue;
            }
            if !file_type.is_file() || !is_text_candidate(&name_text) {
                continue;
            }
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(_) => {
                    truncated = true;
                    continue;
                }
            };
            if metadata.len() > MAX_FILE_BYTES
                || indexed_bytes.saturating_add(metadata.len()) > MAX_INDEX_BYTES
            {
                truncated = true;
                continue;
            }
            let relative = match entry.path().strip_prefix(&root) {
                Ok(relative) => relative.to_string_lossy().replace('\\', "/"),
                Err(_) => continue,
            };
            files.push(relative);
            indexed_bytes = indexed_bytes.saturating_add(metadata.len());
            if files.len() >= MAX_FILES {
                truncated = true;
                break;
            }
        }
        if files.len() >= MAX_FILES {
            break;
        }
    }
    files.sort();
    Ok(ProjectSnapshot {
        root,
        files,
        indexed_bytes,
        truncated,
        directories_scanned,
    })
}

fn is_text_candidate(name: &str) -> bool {
    if IMPORTANT_FILES
        .iter()
        .any(|important| name.eq_ignore_ascii_case(important))
        || name.eq_ignore_ascii_case("Dockerfile")
        || name.eq_ignore_ascii_case(".gitignore")
        || name.eq_ignore_ascii_case(".editorconfig")
    {
        return true;
    }
    let extension = name
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase());
    matches!(
        extension.as_deref(),
        Some(
            "rs" | "toml"
                | "md"
                | "txt"
                | "json"
                | "jsonc"
                | "yaml"
                | "yml"
                | "xml"
                | "html"
                | "css"
                | "scss"
                | "js"
                | "jsx"
                | "mjs"
                | "cjs"
                | "ts"
                | "tsx"
                | "mts"
                | "cts"
                | "py"
                | "pyi"
                | "go"
                | "mod"
                | "sum"
                | "c"
                | "h"
                | "cc"
                | "cpp"
                | "hpp"
                | "cmake"
                | "sh"
                | "bash"
                | "zsh"
                | "fish"
                | "lua"
                | "sql"
                | "proto"
                | "graphql"
                | "vue"
                | "svelte"
                | "ex"
                | "exs"
                | "java"
                | "kt"
                | "swift"
                | "cs"
                | "php"
                | "rb"
                | "pl"
                | "r"
                | "jl"
                | "dart"
                | "scala"
                | "clj"
                | "cljs"
                | "edn"
                | "elm"
                | "hs"
                | "lhs"
                | "cabal"
                | "tf"
                | "hcl"
                | "ini"
                | "cfg"
                | "conf"
                | "properties"
                | "patch"
                | "diff"
                | "lock"
                | "csv"
                | "rst"
                | "adoc"
        )
    )
}

fn is_hidden_or_sensitive_component(name: &str) -> bool {
    if name.starts_with('.') {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    let credential_marker = [
        "secret",
        "credential",
        "password",
        "api_key",
        "api-key",
        "apikey",
        "private_key",
        "private-key",
        "access_token",
        "access-token",
        "refresh_token",
        "refresh-token",
        "bearer_token",
        "bearer-token",
    ]
    .iter()
    .any(|marker| lower.contains(marker));
    let stem = Path::new(&lower)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(&lower);
    let private_directory = lower == "private";
    let token_name =
        matches!(stem, "token" | "tokens") || stem.ends_with("_token") || stem.ends_with("-token");
    let private_key_name = lower.starts_with("id_rsa") || lower.starts_with("id_ed25519");
    let sensitive_extension = Path::new(&lower)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension,
                "pem" | "key" | "p12" | "pfx" | "jks" | "keystore"
            )
        });
    credential_marker || private_directory || token_name || private_key_name || sensitive_extension
}

pub fn read_project_file(root: &Path, relative_path: &str) -> Result<String, String> {
    let root = fs::canonicalize(root)
        .map_err(|error| format!("Could not open project folder: {error}"))?;
    let relative = validate_relative_path(relative_path)?;
    if !is_local_context_metadata_path(&relative)
        && relative.components().any(|component| {
            component
                .as_os_str()
                .to_str()
                .is_some_and(is_hidden_or_sensitive_component)
        })
    {
        return Err("Hidden or credential-like project paths cannot be read.".to_string());
    }

    let mut current = root.clone();
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return Err("Project file path contains an unsupported component.".to_string());
        };
        current.push(part);
        let metadata = fs::symlink_metadata(&current)
            .map_err(|error| format!("Could not read project path: {error}"))?;
        if metadata.file_type().is_symlink() {
            return Err("Project file paths may not traverse symlinks.".to_string());
        }
    }

    let candidate = root.join(relative);
    let canonical = fs::canonicalize(&candidate)
        .map_err(|error| format!("Could not read project file: {error}"))?;
    if !canonical.starts_with(&root) {
        return Err("Project file path resolves outside the selected folder.".to_string());
    }
    let metadata = fs::metadata(&canonical)
        .map_err(|error| format!("Could not read project file metadata: {error}"))?;
    if !metadata.is_file() {
        return Err("Project file path must refer to a regular file.".to_string());
    }
    if metadata.len() > MAX_READ_BYTES as u64 {
        return Err(format!(
            "Project file exceeds the {}-byte read limit.",
            MAX_READ_BYTES
        ));
    }
    let bytes =
        fs::read(&canonical).map_err(|error| format!("Could not read project file: {error}"))?;
    String::from_utf8(bytes).map_err(|_| "Project file is not valid UTF-8 text.".to_string())
}

fn is_local_context_metadata_path(path: &Path) -> bool {
    let mut components = path.components();
    let Some(Component::Normal(parent)) = components.next() else {
        return false;
    };
    let Some(Component::Normal(file)) = components.next() else {
        return false;
    };
    components.next().is_none()
        && parent.to_str() == Some(".localloop")
        && matches!(
            file.to_str(),
            Some("project_state.md" | "assistant_notes.md")
        )
}

fn validate_relative_path(path: &str) -> Result<PathBuf, String> {
    if path.trim().is_empty() || path.contains('\\') {
        return Err("Provide a non-empty project-relative path using `/` separators.".to_string());
    }
    let path = Path::new(path);
    if path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(
            "Project-relative path may not be absolute or contain `.` / `..` components."
                .to_string(),
        );
    }
    Ok(path.to_path_buf())
}

pub fn read_project_notes(root: &Path) -> Result<String, String> {
    let root = fs::canonicalize(root)
        .map_err(|error| format!("Could not open project folder: {error}"))?;
    if !root.is_dir() {
        return Err("Project path must be an existing directory.".to_string());
    }
    let Some(context_dir) = existing_local_context_dir(&root)? else {
        return Ok(String::new());
    };
    let path = context_dir.join("assistant_notes.md");
    let metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(error) => return Err(format!("Could not inspect project notes: {error}")),
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("Project notes must be a regular file, not a symlink.".to_string());
    }
    if metadata.len() > MAX_PROJECT_NOTES_BYTES as u64 {
        return Err(format!(
            "Project notes exceed the {MAX_PROJECT_NOTES_BYTES}-byte limit."
        ));
    }
    let file =
        fs::File::open(&path).map_err(|error| format!("Could not open project notes: {error}"))?;
    let mut limited = file.take((MAX_PROJECT_NOTES_BYTES + 1) as u64);
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read project notes: {error}"))?;
    if bytes.len() > MAX_PROJECT_NOTES_BYTES {
        return Err(format!(
            "Project notes exceed the {MAX_PROJECT_NOTES_BYTES}-byte limit."
        ));
    }
    String::from_utf8(bytes).map_err(|_| "Project notes are not valid UTF-8 text.".to_string())
}

pub fn write_project_notes(root: &Path, notes: &str) -> Result<(), String> {
    if notes.len() > MAX_PROJECT_NOTES_BYTES {
        return Err(format!(
            "Project notes exceed the {MAX_PROJECT_NOTES_BYTES}-byte limit."
        ));
    }
    if notes.contains('\0') {
        return Err("Project notes may not contain a NUL byte.".to_string());
    }
    write_local_context_file(root, "assistant_notes.md", notes, "project notes")
}

fn existing_local_context_dir(root: &Path) -> Result<Option<PathBuf>, String> {
    let context_dir = root.join(".localloop");
    let metadata = match fs::symlink_metadata(&context_dir) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("Could not inspect `.localloop`: {error}")),
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(
            "Refusing to access context files through a non-directory `.localloop` path."
                .to_string(),
        );
    }
    Ok(Some(context_dir))
}

pub fn search_project(root: &Path, query: &str, limit: usize) -> Result<Vec<SearchHit>, String> {
    let query_terms = terms(query);
    if query_terms.is_empty() {
        return Err(
            "Search query needs at least one word of three or more characters.".to_string(),
        );
    }
    let snapshot = scan_project(root)?;
    let mut hits = Vec::new();
    for relative in snapshot.files {
        let content = match read_project_file(&snapshot.root, &relative) {
            Ok(content) => content,
            Err(_) => continue,
        };
        for (index, line) in content.lines().enumerate() {
            let lower = line.to_lowercase();
            let score = query_terms
                .iter()
                .filter(|term| lower.contains(term.as_str()))
                .count();
            if score == 0 {
                continue;
            }
            hits.push(SearchHit {
                path: relative.clone(),
                line: index + 1,
                score,
                snippet: truncate_utf8(line.trim(), 360),
            });
            if hits.len() >= MAX_SEARCH_HITS.saturating_mul(8) {
                break;
            }
        }
    }
    hits.sort_by_key(|hit| (Reverse(hit.score), hit.path.clone(), hit.line));
    hits.truncate(limit.clamp(1, MAX_SEARCH_HITS));
    Ok(hits)
}

fn source_offset(source: &str, location: proc_macro2::LineColumn) -> usize {
    let mut offset = 0_usize;
    for (index, line) in source.split_inclusive('\n').enumerate() {
        if index + 1 == location.line {
            return offset.saturating_add(location.column).min(source.len());
        }
        offset = offset.saturating_add(line.len());
    }
    source.len()
}

fn rust_module_prefix(relative_path: &str) -> Vec<String> {
    let mut parts = Path::new(relative_path)
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .map(str::to_string)
        .collect::<Vec<_>>();
    if parts.first().is_some_and(|part| part == "src") {
        parts.remove(0);
    }
    let Some(file_name) = parts.pop() else {
        return Vec::new();
    };
    if !matches!(file_name.as_str(), "lib.rs" | "main.rs" | "mod.rs") {
        if let Some(stem) = Path::new(&file_name)
            .file_stem()
            .and_then(|stem| stem.to_str())
        {
            parts.push(stem.to_string());
        }
    }
    parts
}

fn rust_qualified_name(module: &[String], suffix: &str) -> String {
    let mut parts = Vec::with_capacity(module.len().saturating_add(2));
    parts.push("crate".to_string());
    parts.extend(module.iter().cloned());
    parts.push(suffix.to_string());
    parts.join("::")
}

fn add_ast_symbol(
    symbols: &mut Vec<SourceSymbol>,
    kind: &'static str,
    ident: &syn::Ident,
    module: &[String],
    suffix: &str,
    path: &str,
    source: &str,
) {
    if symbols.len() >= MAX_CODE_SYMBOLS {
        return;
    }
    let span = ident.span();
    let start = span.start();
    let end = span.end();
    let start_byte = source_offset(source, start);
    let end_byte = source_offset(source, end).max(start_byte);
    symbols.push(SourceSymbol {
        kind,
        name: ident.to_string().trim_start_matches("r#").to_string(),
        qualified_name: rust_qualified_name(module, suffix),
        path: path.to_string(),
        line: start.line,
        column: start.column,
        end_line: end.line,
        end_column: end.column,
        start_byte,
        end_byte,
        ast_backed: true,
        references: 0,
        reference_examples: Vec::new(),
    });
}

fn rust_type_path(ty: &syn::Type) -> Option<String> {
    let syn::Type::Path(type_path) = ty else {
        return None;
    };
    let segments = type_path
        .path
        .segments
        .iter()
        .map(|segment| segment.ident.to_string())
        .collect::<Vec<_>>();
    (!segments.is_empty()).then(|| segments.join("::"))
}

fn collect_rust_items(
    items: &[syn::Item],
    module: &[String],
    path: &str,
    source: &str,
    symbols: &mut Vec<SourceSymbol>,
    scan_truncated: &mut bool,
) {
    for item in items {
        if symbols.len() >= MAX_CODE_SYMBOLS {
            *scan_truncated = true;
            return;
        }
        match item {
            syn::Item::Const(item) => add_ast_symbol(
                symbols,
                "constant",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Enum(item) => add_ast_symbol(
                symbols,
                "enum",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Fn(item) => add_ast_symbol(
                symbols,
                "function",
                &item.sig.ident,
                module,
                &item.sig.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Impl(item) => {
                let type_name = rust_type_path(&item.self_ty).unwrap_or_else(|| "impl".to_string());
                let mut impl_module = module.to_vec();
                if let Some((_, trait_path, _)) = &item.trait_ {
                    let trait_name = trait_path
                        .segments
                        .iter()
                        .map(|segment| segment.ident.to_string())
                        .collect::<Vec<_>>()
                        .join("::");
                    if !trait_name.is_empty() {
                        impl_module.push(format!("{type_name} as {trait_name}"));
                    }
                } else {
                    impl_module.push(type_name);
                }
                for member in &item.items {
                    match member {
                        syn::ImplItem::Fn(method) => add_ast_symbol(
                            symbols,
                            "method",
                            &method.sig.ident,
                            &impl_module,
                            &method.sig.ident.to_string(),
                            path,
                            source,
                        ),
                        syn::ImplItem::Const(value) => add_ast_symbol(
                            symbols,
                            "associated constant",
                            &value.ident,
                            &impl_module,
                            &value.ident.to_string(),
                            path,
                            source,
                        ),
                        syn::ImplItem::Type(value) => add_ast_symbol(
                            symbols,
                            "associated type",
                            &value.ident,
                            &impl_module,
                            &value.ident.to_string(),
                            path,
                            source,
                        ),
                        _ => {}
                    }
                }
            }
            syn::Item::Macro(item) => {
                if let Some(ident) = &item.ident {
                    add_ast_symbol(
                        symbols,
                        "macro",
                        ident,
                        module,
                        &ident.to_string(),
                        path,
                        source,
                    );
                }
            }
            syn::Item::Mod(item) => {
                add_ast_symbol(
                    symbols,
                    "module",
                    &item.ident,
                    module,
                    &item.ident.to_string(),
                    path,
                    source,
                );
                if let Some((_, nested)) = &item.content {
                    let mut nested_module = module.to_vec();
                    nested_module.push(item.ident.to_string());
                    collect_rust_items(
                        nested,
                        &nested_module,
                        path,
                        source,
                        symbols,
                        scan_truncated,
                    );
                }
            }
            syn::Item::Static(item) => add_ast_symbol(
                symbols,
                "static",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Struct(item) => add_ast_symbol(
                symbols,
                "struct",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Trait(item) => {
                add_ast_symbol(
                    symbols,
                    "trait",
                    &item.ident,
                    module,
                    &item.ident.to_string(),
                    path,
                    source,
                );
                let mut trait_module = module.to_vec();
                trait_module.push(item.ident.to_string());
                for member in &item.items {
                    match member {
                        syn::TraitItem::Fn(method) => add_ast_symbol(
                            symbols,
                            "trait method",
                            &method.sig.ident,
                            &trait_module,
                            &method.sig.ident.to_string(),
                            path,
                            source,
                        ),
                        syn::TraitItem::Const(value) => add_ast_symbol(
                            symbols,
                            "associated constant",
                            &value.ident,
                            &trait_module,
                            &value.ident.to_string(),
                            path,
                            source,
                        ),
                        syn::TraitItem::Type(value) => add_ast_symbol(
                            symbols,
                            "associated type",
                            &value.ident,
                            &trait_module,
                            &value.ident.to_string(),
                            path,
                            source,
                        ),
                        _ => {}
                    }
                }
            }
            syn::Item::TraitAlias(item) => add_ast_symbol(
                symbols,
                "trait alias",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Type(item) => add_ast_symbol(
                symbols,
                "type",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            syn::Item::Union(item) => add_ast_symbol(
                symbols,
                "union",
                &item.ident,
                module,
                &item.ident.to_string(),
                path,
                source,
            ),
            _ => {}
        }
    }
}

struct ReferenceCollector {
    source_path: String,
    max_references: usize,
    references: Vec<CodeReference>,
    truncated: bool,
}

impl<'ast> syn::visit::Visit<'ast> for ReferenceCollector {
    fn visit_path(&mut self, path: &'ast syn::Path) {
        if let Some(last) = path.segments.last() {
            let location = last.ident.span().start();
            if self.references.len() < self.max_references {
                self.references.push(CodeReference {
                    name: last.ident.to_string().trim_start_matches("r#").to_string(),
                    syntax_path: path
                        .segments
                        .iter()
                        .map(|segment| segment.ident.to_string())
                        .collect::<Vec<_>>()
                        .join("::"),
                    path: self.source_path.clone(),
                    line: location.line,
                    column: location.column,
                });
            } else {
                self.truncated = true;
            }
        }
        syn::visit::visit_path(self, path);
    }
}

fn reference_summary(references: &[CodeReference]) -> HashMap<String, (usize, Vec<String>)> {
    let mut summary = HashMap::<String, (usize, Vec<String>)>::new();
    for reference in references {
        let entry = summary
            .entry(reference.name.clone())
            .or_insert_with(|| (0, Vec::new()));
        entry.0 = entry.0.saturating_add(1);
        if entry.1.len() < 2 {
            entry.1.push(format!(
                "{} at {}:{}:{}",
                reference.syntax_path, reference.path, reference.line, reference.column
            ));
        }
    }
    summary
}

fn source_identifier(token: &str) -> Option<String> {
    let mut end = 0;
    for (index, character) in token.char_indices() {
        let valid = if index == 0 {
            character == '_' || character == '$' || character.is_alphabetic()
        } else {
            character == '_' || character == '$' || character.is_alphanumeric()
        };
        if !valid {
            break;
        }
        end = index + character.len_utf8();
    }
    (end > 0).then(|| token[..end].to_string())
}

fn extract_python_symbol(line: &str) -> Option<(&'static str, String)> {
    let mut code = line.trim_start();
    if code.is_empty() || code.starts_with('#') || code.starts_with('@') {
        return None;
    }
    if let Some(after_async) = code.strip_prefix("async ") {
        code = after_async.trim_start();
    }
    let (kind, name_text) = if let Some(rest) = code.strip_prefix("def ") {
        ("function", rest)
    } else {
        ("class", code.strip_prefix("class ")?)
    };
    let token = name_text
        .split(|character: char| character.is_whitespace() || matches!(character, '(' | ':' | '['))
        .next()?;
    Some((kind, source_identifier(token)?))
}

fn extract_javascript_symbol(line: &str) -> Option<(&'static str, String)> {
    let mut code = line.trim_start();
    if code.is_empty()
        || code.starts_with("//")
        || code.starts_with("/*")
        || code.starts_with('*')
        || code.starts_with('#')
    {
        return None;
    }
    code = code
        .split_once("//")
        .map_or(code, |(before_comment, _)| before_comment)
        .trim_start();

    loop {
        let first = code.split_whitespace().next()?;
        if matches!(
            first,
            "export" | "default" | "declare" | "abstract" | "async"
        ) {
            code = code[first.len()..].trim_start();
        } else {
            break;
        }
    }

    let keyword = code.split_whitespace().next()?;
    let after_keyword = code[keyword.len()..].trim_start();
    let (kind, name_text) = match keyword {
        "function" | "function*" => {
            let name_text = after_keyword
                .strip_prefix('*')
                .unwrap_or(after_keyword)
                .trim_start();
            ("function", name_text)
        }
        "class" => ("class", after_keyword),
        "interface" => ("interface", after_keyword),
        "type" => ("type", after_keyword),
        "enum" => ("enum", after_keyword),
        "namespace" => ("namespace", after_keyword),
        "const" | "let" | "var" => {
            let name = source_identifier(after_keyword.split_whitespace().next()?)?;
            let remainder = after_keyword.get(name.len()..)?;
            if remainder.contains("=>") || remainder.contains("function") {
                return Some(("function", name));
            }
            return None;
        }
        _ => return None,
    };
    let token = name_text
        .split(|character: char| {
            !character.is_alphanumeric() && character != '_' && character != '$'
        })
        .next()?;
    Some((kind, source_identifier(token)?))
}

fn supports_code_outline(path: &str) -> bool {
    let Some(extension) = Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
    else {
        return false;
    };
    matches!(
        extension.as_str(),
        "rs" | "py" | "pyi" | "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx" | "mts" | "cts"
    )
}

fn extract_code_symbol(path: &str, line: &str) -> Option<(&'static str, String)> {
    let extension = Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())?
        .to_ascii_lowercase();
    match extension.as_str() {
        "rs" => None,
        "py" | "pyi" => extract_python_symbol(line),
        "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx" | "mts" | "cts" => {
            extract_javascript_symbol(line)
        }
        _ => None,
    }
}

fn build_code_symbol_index(snapshot: &ProjectSnapshot) -> CodeSymbolIndex {
    let mut index = CodeSymbolIndex::default();
    let mut references = Vec::new();
    let mut scanned_files = 0_usize;
    let mut scanned_bytes = 0_usize;

    for relative in &snapshot.files {
        if !supports_code_outline(relative) {
            continue;
        }
        if scanned_files >= MAX_CODE_SYMBOL_FILES
            || scanned_bytes >= MAX_CODE_SYMBOL_SCAN_BYTES
            || index.symbols.len() >= MAX_CODE_SYMBOLS
        {
            index.scan_truncated = true;
            break;
        }
        scanned_files += 1;
        let Ok(contents) = read_project_file(&snapshot.root, relative) else {
            continue;
        };
        if scanned_bytes.saturating_add(contents.len()) > MAX_CODE_SYMBOL_SCAN_BYTES {
            index.scan_truncated = true;
            break;
        }
        scanned_bytes = scanned_bytes.saturating_add(contents.len());
        let extension = Path::new(relative)
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();

        if extension == "rs" {
            index.rust_files_scanned += 1;
            match syn::parse_file(&contents) {
                Ok(file) => {
                    collect_rust_items(
                        &file.items,
                        &rust_module_prefix(relative),
                        relative,
                        &contents,
                        &mut index.symbols,
                        &mut index.scan_truncated,
                    );
                    let mut visitor = ReferenceCollector {
                        source_path: relative.clone(),
                        max_references: MAX_CODE_REFERENCES.saturating_sub(references.len()),
                        references: Vec::new(),
                        truncated: false,
                    };
                    syn::visit::Visit::visit_file(&mut visitor, &file);
                    index.references_truncated |= visitor.truncated;
                    references.extend(visitor.references);
                    if references.len() > MAX_CODE_REFERENCES {
                        references.truncate(MAX_CODE_REFERENCES);
                        index.references_truncated = true;
                    }
                }
                Err(error) => {
                    if index.rust_parse_errors.len() < 12 {
                        index
                            .rust_parse_errors
                            .push((relative.clone(), truncate_utf8(&error.to_string(), 120)));
                    }
                }
            }
        } else {
            index.heuristic_files_scanned += 1;
            for (line_index, line) in contents.lines().enumerate() {
                let Some((kind, name)) = extract_code_symbol(relative, line) else {
                    continue;
                };
                let column = line.find(&name).unwrap_or(0);
                let start_byte = source_offset(
                    &contents,
                    proc_macro2::LineColumn {
                        line: line_index + 1,
                        column,
                    },
                );
                index.symbols.push(SourceSymbol {
                    kind,
                    qualified_name: format!("{relative}::{name}"),
                    name: name.clone(),
                    path: relative.clone(),
                    line: line_index + 1,
                    column,
                    end_line: line_index + 1,
                    end_column: column.saturating_add(name.len()),
                    start_byte,
                    end_byte: start_byte.saturating_add(name.len()).min(contents.len()),
                    ast_backed: false,
                    references: 0,
                    reference_examples: Vec::new(),
                });
                if index.symbols.len() >= MAX_CODE_SYMBOLS {
                    index.scan_truncated = true;
                    break;
                }
            }
        }
        if index.scan_truncated {
            break;
        }
    }

    let references_by_name = reference_summary(&references);
    for symbol in &mut index.symbols {
        if !symbol.ast_backed {
            continue;
        }
        if let Some((count, examples)) = references_by_name.get(&symbol.name) {
            symbol.references = *count;
            symbol.reference_examples = examples.clone();
        }
    }
    index.symbols.sort_by(|left, right| {
        left.path
            .cmp(&right.path)
            .then_with(|| left.line.cmp(&right.line))
            .then_with(|| left.column.cmp(&right.column))
            .then_with(|| left.qualified_name.cmp(&right.qualified_name))
    });
    index
}

fn format_symbol_definition(symbol: &SourceSymbol) -> String {
    if symbol.ast_backed {
        let mut entry = format!(
            "- `{}` `{}` — `{}` span `{}:{}-{}:{}` (bytes {}..{})",
            symbol.kind,
            symbol.qualified_name,
            symbol.path,
            symbol.line,
            symbol.column,
            symbol.end_line,
            symbol.end_column,
            symbol.start_byte,
            symbol.end_byte
        );
        if symbol.references > 0 {
            entry.push_str(&format!("; {} name-matched path refs", symbol.references));
            if !symbol.reference_examples.is_empty() {
                entry.push_str(&format!(" (e.g. {})", symbol.reference_examples.join("; ")));
            }
        }
        entry.push('\n');
        entry
    } else {
        format!(
            "- `{}` `{}` — `{}:{}` (heuristic, line-based)\n",
            symbol.kind, symbol.name, symbol.path, symbol.line
        )
    }
}

fn format_code_symbol_map(index: &CodeSymbolIndex) -> (String, usize) {
    let symbol_count = index.symbols.len();
    let mut output = String::new();
    let mut output_truncated = index.scan_truncated;
    let marker = "- … symbol map shortened by scan or byte limit\n";
    let entry_limit = MAX_CODE_SYMBOL_MAP_BYTES.saturating_sub(marker.len());
    for symbol in &index.symbols {
        let entry = format_symbol_definition(symbol);
        if output.len().saturating_add(entry.len()) > entry_limit {
            output_truncated = true;
            break;
        }
        output.push_str(&entry);
    }
    if (output_truncated || index.references_truncated)
        && output.len().saturating_add(marker.len()) <= MAX_CODE_SYMBOL_MAP_BYTES
    {
        output.push_str(marker);
    }
    (output, symbol_count)
}

fn rank_code_symbols<'a>(index: &'a CodeSymbolIndex, task: &str) -> Vec<(&'a SourceSymbol, usize)> {
    let query_terms = terms(task);
    let mut ranked = index
        .symbols
        .iter()
        .filter_map(|symbol| {
            let name = symbol.name.to_lowercase();
            let qualified = symbol.qualified_name.to_lowercase();
            let path = symbol.path.to_lowercase();
            let score = query_terms
                .iter()
                .map(|term| {
                    if name == *term {
                        12
                    } else if name.contains(term) {
                        8
                    } else if qualified.contains(term) {
                        5
                    } else if path.contains(term) {
                        2
                    } else {
                        0
                    }
                })
                .sum::<usize>();
            (score > 0).then_some((symbol, score))
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|(left, left_score), (right, right_score)| {
        Reverse(*left_score)
            .cmp(&Reverse(*right_score))
            .then_with(|| Reverse(left.references).cmp(&Reverse(right.references)))
            .then_with(|| left.path.cmp(&right.path))
            .then_with(|| left.line.cmp(&right.line))
            .then_with(|| left.qualified_name.cmp(&right.qualified_name))
    });
    ranked
}

fn matched_code_symbol_context(index: &CodeSymbolIndex, task: &str, max_bytes: usize) -> String {
    if max_bytes < 128 {
        return String::new();
    }
    let ranked = rank_code_symbols(index, task);
    if ranked.is_empty() {
        return String::new();
    }
    let mut output = String::from("## Matching code symbols (task-ranked)\n");
    let mut included = 0_usize;
    for (symbol, _) in ranked.into_iter().take(MAX_MATCHED_SYMBOLS) {
        let entry = format_symbol_definition(symbol);
        if output.len().saturating_add(entry.len()) > max_bytes {
            break;
        }
        output.push_str(&entry);
        included += 1;
    }
    if included == 0 {
        String::new()
    } else {
        output
    }
}

fn format_project_inventory(snapshot: &ProjectSnapshot) -> String {
    let mut output = String::new();
    let mut total = 0usize;
    let mut append_group = |label: &str, paths: Vec<&String>| {
        if paths.is_empty() || total >= MAX_INVENTORY_ENTRIES {
            return;
        }
        let header = format!("\n### {label}\n");
        if output.len().saturating_add(header.len()) > MAX_INVENTORY_BYTES {
            return;
        }
        output.push_str(&header);
        for path in paths.into_iter().take(MAX_INVENTORY_ENTRIES - total) {
            let entry = format!("- `{path}`\n");
            if output.len().saturating_add(entry.len()) > MAX_INVENTORY_BYTES {
                break;
            }
            output.push_str(&entry);
            total += 1;
        }
    };
    let tests = snapshot
        .files
        .iter()
        .filter(|path| {
            let lower = path.to_ascii_lowercase();
            lower
                .split('/')
                .any(|part| matches!(part, "tests" | "test" | "__tests__"))
                || lower.ends_with("_test.rs")
                || lower.ends_with("_test.go")
                || lower.ends_with(".test.js")
                || lower.ends_with(".test.ts")
                || lower.ends_with(".spec.js")
                || lower.ends_with(".spec.ts")
        })
        .collect();
    append_group("Likely test files (path/name heuristic)", tests);
    let builds = snapshot
        .files
        .iter()
        .filter(|path| {
            let base = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
            matches!(
                base.as_str(),
                "cargo.toml"
                    | "package.json"
                    | "pyproject.toml"
                    | "go.mod"
                    | "makefile"
                    | "cmakelists.txt"
                    | "dockerfile"
                    | "build.gradle"
                    | "build.gradle.kts"
                    | "pom.xml"
                    | "justfile"
            )
        })
        .collect();
    append_group("Build and package files (filename heuristic)", builds);
    let imports = snapshot
        .files
        .iter()
        .filter(|path| {
            Path::new(path)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "rs" | "py"
                            | "pyi"
                            | "js"
                            | "jsx"
                            | "mjs"
                            | "cjs"
                            | "ts"
                            | "tsx"
                            | "mts"
                            | "cts"
                            | "go"
                            | "java"
                            | "kt"
                            | "cs"
                    )
                })
        })
        .collect();
    append_group(
        "Import-bearing source candidates (extension heuristic)",
        imports,
    );
    let canary_paths = snapshot
        .files
        .iter()
        .filter(|path| {
            let base = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
            matches!(
                base.as_str(),
                "rust-toolchain"
                    | "rust-toolchain.toml"
                    | ".nvmrc"
                    | ".node-version"
                    | ".python-version"
                    | "go.mod"
                    | "cargo.toml"
                    | "package.json"
                    | "pyproject.toml"
                    | "makefile"
                    | "justfile"
            ) || path
                .to_ascii_lowercase()
                .split('/')
                .any(|part| matches!(part, "tests" | "test" | "__tests__"))
                || base.ends_with("_test.rs")
                || base.ends_with("_test.go")
                || base.ends_with(".test.ts")
                || base.ends_with(".test.js")
        })
        .collect();
    append_group("Compatibility-canary inputs (candidate toolchain/version and test entry points; inspect locally)", canary_paths);
    output
}

fn symbol_context_slice(snapshot: &ProjectSnapshot, symbol: &SourceSymbol) -> Option<String> {
    let content = read_project_file(&snapshot.root, &symbol.path).ok()?;
    let lines = content.lines().collect::<Vec<_>>();
    let start = symbol.line.saturating_sub(1);
    if start >= lines.len() {
        return None;
    }
    Some(truncate_utf8(
        &lines[start..lines.len().min(start + 4)].join("\n"),
        MAX_SYMBOL_SLICE_BYTES,
    ))
}

pub fn refresh_project_context(root: &Path) -> Result<(ProjectSnapshot, String), String> {
    let snapshot = scan_project(root)?;
    let mut context = String::from(
        "# LocalLoop project state\n\nGenerated from a bounded local scan. This is a navigation aid, not a full copy of the repository. Rebuild it after significant project changes.\n\n",
    );
    context.push_str(&format!(
        "Indexed text files: {}\nDirectories visited: {}\nApproximate indexed text size: {} bytes\nScan truncated by a safety limit: {}\n\n",
        snapshot.files.len(), snapshot.directories_scanned, snapshot.indexed_bytes, snapshot.truncated
    ));
    let symbol_index = build_code_symbol_index(&snapshot);
    let (symbol_map, symbol_count) = format_code_symbol_map(&symbol_index);
    context.push_str(&format!(
        "## Code symbol map (Rust AST; other-language heuristics)\nRecognized {symbol_count} definitions in {} Rust source files and {} Python/JavaScript/TypeScript heuristic files. Rust definitions include nested inline modules, structs, traits, functions, impl/trait members, and identifier source spans; path references are syntactic, name-matched hints, not compiler-resolved references. Macro bodies, cfg-specific selection, external crates, and full name resolution are not analyzed. Python, JavaScript, and TypeScript remain line-based heuristics, not parsers. Scans at most {MAX_CODE_SYMBOL_FILES} supported source files and {MAX_CODE_SYMBOL_SCAN_BYTES} bytes, reads at most {MAX_READ_BYTES} bytes per file, keeps at most {MAX_CODE_SYMBOLS} definitions and {MAX_CODE_REFERENCES} Rust path references, and caps the persisted symbol map at {MAX_CODE_SYMBOL_MAP_BYTES} bytes. Hidden paths and common credential/private-key filenames are excluded. This is not an LSP or semantic CLM index.\n",
        symbol_index.rust_files_scanned,
        symbol_index.heuristic_files_scanned
    ));
    if !symbol_index.rust_parse_errors.is_empty() {
        context.push_str(&format!(
            "Rust AST parse failures: {} file(s); malformed files are not indexed.\n",
            symbol_index.rust_parse_errors.len()
        ));
        for (path, error) in &symbol_index.rust_parse_errors {
            context.push_str(&format!("- `{path}`: {error}\n"));
        }
    }
    if symbol_map.is_empty() {
        context.push_str("No supported definitions were recognized.\n");
    } else {
        context.push_str(&symbol_map);
    }
    context.push_str("\n## Repository inventory (heuristics; not semantic dependency analysis; canary inputs are candidate clues, not validated commands)\n");
    context.push_str(&format_project_inventory(&snapshot));
    context.push_str("\n## Symbol context slices (nearby source lines; not complete bodies)\n");
    let mut slice_bytes = 0usize;
    for symbol in symbol_index.symbols.iter().take(8) {
        let Some(slice) = symbol_context_slice(&snapshot, symbol) else {
            continue;
        };
        let evidence = if symbol.ast_backed {
            "Rust AST location"
        } else {
            "heuristic location"
        };
        let entry = format!(
            "- `{}` `{}` ({}:{}; {})\n```text\n{}\n```\n",
            symbol.qualified_name, symbol.path, symbol.line, symbol.column, evidence, slice
        );
        if slice_bytes.saturating_add(entry.len()) > 2 * 1024 {
            break;
        }
        context.push_str(&entry);
        slice_bytes += entry.len();
    }
    context.push_str("## File map\n");
    let file_map_start = context.len();
    for path in snapshot.files.iter().take(220) {
        let entry = format!("- {path}\n");
        if context
            .len()
            .saturating_sub(file_map_start)
            .saturating_add(entry.len())
            > MAX_FILE_MAP_BYTES
        {
            let marker = "- … file list shortened by context limit\n";
            if context
                .len()
                .saturating_sub(file_map_start)
                .saturating_add(marker.len())
                <= MAX_FILE_MAP_BYTES
            {
                context.push_str(marker);
            }
            break;
        }
        context.push_str(&entry);
    }
    context.push_str("\n## Project entry points\n");
    let mut important_total = 0_usize;
    for relative in &snapshot.files {
        let basename = relative.rsplit('/').next().unwrap_or(relative);
        if !IMPORTANT_FILES
            .iter()
            .any(|name| basename.eq_ignore_ascii_case(name))
        {
            continue;
        }
        let Ok(contents) = read_project_file(&snapshot.root, relative) else {
            continue;
        };
        let remaining = MAX_CONTEXT_FILE_BYTES.saturating_sub(context.len());
        if remaining < 128 {
            break;
        }
        let budget = MAX_IMPORTANT_FILE_BYTES.min(remaining.saturating_sub(64));
        context.push_str(&format!("\n### {relative}\n```text\n"));
        context.push_str(&truncate_utf8(&contents, budget));
        context.push_str("\n```\n");
        important_total += 1;
        if important_total >= 6 || context.len() >= MAX_CONTEXT_FILE_BYTES {
            break;
        }
    }
    if important_total == 0 {
        context.push_str("No common README or language manifest was found.\n");
    }
    context.truncate(utf8_boundary(&context, MAX_CONTEXT_FILE_BYTES));
    write_context_file(&snapshot.root, &context)?;
    Ok((snapshot, context))
}

fn write_context_file(root: &Path, contents: &str) -> Result<(), String> {
    write_local_context_file(root, "project_state.md", contents, "project context")
}

fn write_local_context_file(
    root: &Path,
    file_name: &str,
    contents: &str,
    description: &str,
) -> Result<(), String> {
    let root = fs::canonicalize(root)
        .map_err(|error| format!("Could not open project folder: {error}"))?;
    if !root.is_dir() {
        return Err("Project path must be an existing directory.".to_string());
    }
    let context_dir = match existing_local_context_dir(&root)? {
        Some(context_dir) => context_dir,
        None => {
            let context_dir = root.join(".localloop");
            match fs::create_dir(&context_dir) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(format!("Could not create `.localloop`: {error}")),
            }
            existing_local_context_dir(&root)?.ok_or_else(|| {
                "Could not create the local project context directory.".to_string()
            })?
        }
    };
    let destination = context_dir.join(file_name);
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let temporary = context_dir.join(format!("{file_name}.{}.{}.tmp", std::process::id(), nonce));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&temporary)
        .map_err(|error| format!("Could not create temporary {description} file: {error}"))?;
    if let Err(error) = file
        .write_all(contents.as_bytes())
        .and_then(|_| file.sync_all())
    {
        let _ = fs::remove_file(&temporary);
        return Err(format!("Could not write {description}: {error}"));
    }
    drop(file);
    fs::rename(&temporary, &destination).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        format!("Could not replace {description} file: {error}")
    })
}

pub fn relevant_context(root: &Path, task: &str, max_bytes: usize) -> Result<String, String> {
    relevant_context_with_corpus(root, task, max_bytes, None)
}

pub fn relevant_context_with_corpus(
    root: &Path,
    task: &str,
    max_bytes: usize,
    corpus_index_path: Option<&Path>,
) -> Result<String, String> {
    let snapshot = scan_project(root)?;
    let budget = max_bytes.min(MAX_CONTEXT_PROMPT_BYTES);
    let corpus_budget = if corpus_index_path.is_some() {
        (budget / 3).min(3 * 1024)
    } else {
        0
    };
    let project_budget = budget.saturating_sub(corpus_budget);
    let project_notes = read_project_notes(&snapshot.root)?;
    let mut output = String::new();
    if !project_notes.trim().is_empty() {
        let notes_header = "## User-maintained project notes (may be truncated)\n";
        let notes_budget = project_budget.min(MAX_PROJECT_NOTES_PROMPT_BYTES);
        if notes_budget > notes_header.len() + 2 {
            output.push_str(notes_header);
            output.push_str(&truncate_utf8(
                &project_notes,
                notes_budget - notes_header.len() - 2,
            ));
            output.push_str("\n\n");
        }
    }
    output.push_str("## Persisted project map\n");
    let saved_state = read_project_file(&snapshot.root, ".localloop/project_state.md")
        .unwrap_or_else(|_| {
            let mut state = String::from("Project files (bounded scan):\n");
            for path in snapshot.files.iter().take(120) {
                state.push_str("- ");
                state.push_str(path);
                state.push('\n');
            }
            state
        });
    let state_budget = project_budget
        .saturating_sub(output.len())
        .min(3_000)
        .min(project_budget / 3);
    output.push_str(&truncate_utf8(&saved_state, state_budget));
    let symbol_index = build_code_symbol_index(&snapshot);
    let symbol_budget = project_budget
        .saturating_sub(output.len())
        .min(project_budget / 4)
        .min(MAX_MATCHED_SYMBOL_BYTES);
    let matched_symbols = matched_code_symbol_context(&symbol_index, task, symbol_budget);
    if !matched_symbols.is_empty() {
        output.push_str("\n\n");
        output.push_str(&matched_symbols);
    }
    output.push_str("\n\n## Relevant files selected by lexical retrieval\n");
    let query_terms = terms(task);
    let mut ranked = Vec::<(usize, String, String)>::new();
    for relative in &snapshot.files {
        let content = match read_project_file(&snapshot.root, relative) {
            Ok(content) => content,
            Err(_) => continue,
        };
        let lower_content = content.to_lowercase();
        let lower_path = relative.to_lowercase();
        let mut score = query_terms
            .iter()
            .map(|term| {
                let path_score = usize::from(lower_path.contains(term.as_str())) * 4;
                let content_score = lower_content.matches(term.as_str()).take(8).count();
                path_score + content_score
            })
            .sum::<usize>();
        if score == 0 {
            let basename = relative.rsplit('/').next().unwrap_or(relative);
            if IMPORTANT_FILES
                .iter()
                .any(|name| basename.eq_ignore_ascii_case(name))
            {
                score = 1;
            }
        }
        if score > 0 {
            ranked.push((score, relative.clone(), content));
        }
    }
    ranked.sort_by_key(|(score, path, _)| (Reverse(*score), path.clone()));
    let mut included = 0_usize;
    for (_, path, content) in ranked.into_iter().take(5) {
        if output.len() >= project_budget.saturating_sub(256) {
            break;
        }
        let remaining = project_budget.saturating_sub(output.len());
        let file_budget = remaining.min(2_500);
        if file_budget < 160 {
            break;
        }
        output.push_str(&format!("\n### {path}\n```\n"));
        output.push_str(&truncate_utf8(&content, file_budget.saturating_sub(64)));
        output.push_str("\n```\n");
        included += 1;
    }
    if included == 0 {
        output.push_str("No source file ranked for this task. Name likely files or symbols in the task to improve retrieval.\n");
    }
    output.truncate(utf8_boundary(&output, project_budget));
    if let Some(index_path) = corpus_index_path {
        let corpus_context =
            crate::corpus_index::context_for_query(index_path, task, corpus_budget)?;
        if !corpus_context.is_empty() && output.len() < budget {
            output.push_str("\n");
            let remaining = budget.saturating_sub(output.len());
            output.push_str(&truncate_utf8(&corpus_context, remaining));
        }
    }
    Ok(output)
}

pub fn snapshot_json(snapshot: &ProjectSnapshot) -> serde_json::Value {
    serde_json::json!({
        "root": snapshot.root.display().to_string(),
        "indexed_text_files": snapshot.files.len(),
        "directories_scanned": snapshot.directories_scanned,
        "indexed_bytes": snapshot.indexed_bytes,
        "truncated": snapshot.truncated,
        "files": snapshot.files.iter().take(500).collect::<Vec<_>>(),
        "file_list_truncated": snapshot.files.len() > 500
    })
}

pub fn truncate_utf8(value: &str, max_bytes: usize) -> String {
    let end = utf8_boundary(value, max_bytes);
    value[..end].to_string()
}

fn utf8_boundary(value: &str, max_bytes: usize) -> usize {
    let mut end = max_bytes.min(value.len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn terms(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    for word in text.split(|character: char| !character.is_alphanumeric() && character != '_') {
        let word = word.to_lowercase();
        if word.chars().count() >= 3 && !result.contains(&word) {
            result.push(word);
            if result.len() >= 24 {
                break;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct TempProject(PathBuf);

    impl TempProject {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "localloop-test-{}-{}",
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

    impl Drop for TempProject {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn repository_inventory_is_bounded_deterministic_and_labels_heuristics() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("tests")).unwrap();
        fs::write(project.0.join("Cargo.toml"), "[package]").unwrap();
        fs::write(project.0.join("tests/check.rs"), "").unwrap();
        fs::write(project.0.join("src.rs"), "use std::fmt;\nfn sample() {}\n").unwrap();
        let snapshot = scan_project(&project.0).unwrap();
        let inventory = format_project_inventory(&snapshot);
        assert!(inventory.contains("Likely test files (path/name heuristic)"));
        assert!(inventory.contains("Build and package files (filename heuristic)"));
        assert!(inventory.contains("Import-bearing source candidates (extension heuristic)"));
        assert!(inventory.contains("tests/check.rs"));
        assert!(inventory.len() <= MAX_INVENTORY_BYTES);
        assert_eq!(inventory, format_project_inventory(&snapshot));
        let index = build_code_symbol_index(&snapshot);
        let symbol = index.symbols.iter().find(|s| s.name == "sample").unwrap();
        let excerpt = symbol_context_slice(&snapshot, symbol).unwrap();
        assert!(excerpt.contains("fn sample()"));
        assert!(excerpt.len() <= MAX_SYMBOL_SLICE_BYTES);
    }

    #[test]
    fn scan_ignores_build_outputs_and_context_directory() {
        let project = TempProject::new();
        fs::write(project.0.join("Cargo.toml"), "[package]\nname='sample'\n").unwrap();
        fs::create_dir_all(project.0.join("target/debug")).unwrap();
        fs::write(project.0.join("target/debug/bloat.rs"), "ignored").unwrap();
        fs::create_dir_all(project.0.join(".localloop")).unwrap();
        fs::write(
            project.0.join(".localloop/project_state.md"),
            "ignored from index",
        )
        .unwrap();
        let snapshot = scan_project(&project.0).unwrap();
        assert_eq!(snapshot.files, vec!["Cargo.toml"]);
    }

    #[test]
    fn project_scan_excludes_hidden_and_credential_like_paths() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::create_dir_all(project.0.join(".hidden")).unwrap();
        fs::write(project.0.join("src/lib.rs"), "pub fn visible() {}\n").unwrap();
        fs::write(project.0.join(".hidden/private.rs"), "pub fn hidden() {}\n").unwrap();
        fs::write(project.0.join(".hidden.rs"), "pub fn hidden_file() {}\n").unwrap();
        fs::write(
            project.0.join("src/credentials.rs"),
            "pub fn credential_helper() {}\n",
        )
        .unwrap();
        fs::write(project.0.join("src/private.pem"), "not source code").unwrap();
        fs::write(project.0.join("src/id_ed25519.key"), "private key").unwrap();
        fs::create_dir_all(project.0.join("src/private")).unwrap();
        fs::write(
            project.0.join("src/private/settings.rs"),
            "pub fn private_settings() {}\n",
        )
        .unwrap();
        fs::write(
            project.0.join("src/api_token.rs"),
            "pub fn api_token() {}\n",
        )
        .unwrap();
        fs::write(project.0.join("src/access-token.json"), "{}\n").unwrap();

        let snapshot = scan_project(&project.0).unwrap();
        assert_eq!(snapshot.files, vec!["src/lib.rs"]);
    }

    #[test]
    fn file_reader_rejects_parent_traversal_and_absolute_paths() {
        let project = TempProject::new();
        fs::write(project.0.join("inside.txt"), "inside").unwrap();
        assert!(read_project_file(&project.0, "../outside.txt").is_err());
        assert!(
            read_project_file(&project.0, project.0.join("inside.txt").to_str().unwrap()).is_err()
        );
    }

    #[test]
    fn context_refresh_writes_only_the_localloop_state_file() {
        let project = TempProject::new();
        fs::write(project.0.join("README.md"), "Example project README").unwrap();
        fs::write(project.0.join("Cargo.toml"), "[package]\nname='sample'\n").unwrap();
        let (snapshot, context) = refresh_project_context(&project.0).unwrap();
        assert_eq!(snapshot.files.len(), 2);
        assert!(context.contains("README.md"));
        assert!(project.0.join(".localloop/project_state.md").is_file());
        assert!(!project
            .0
            .join("README.md")
            .metadata()
            .unwrap()
            .permissions()
            .readonly());
    }

    #[test]
    fn project_notes_round_trip_and_are_prioritized_in_bounded_prompt_context() {
        let project = TempProject::new();
        fs::write(project.0.join("README.md"), "Example project README").unwrap();
        assert!(read_project_notes(&project.0).unwrap().is_empty());

        let notes = "## Decisions\nKeep the public API stable; the remote cache is intentionally disabled.\n";
        write_project_notes(&project.0, notes).unwrap();
        assert_eq!(read_project_notes(&project.0).unwrap(), notes);
        assert_eq!(
            read_project_file(&project.0, PROJECT_NOTES_PATH).unwrap(),
            notes
        );
        refresh_project_context(&project.0).unwrap();
        assert_eq!(read_project_notes(&project.0).unwrap(), notes);

        let context = relevant_context(&project.0, "public API", 2_000).unwrap();
        assert!(context.starts_with("## User-maintained project notes"));
        assert!(context.contains("remote cache is intentionally disabled"));
        assert!(context.len() <= 2_000);

        let oversized = "é".repeat(MAX_PROJECT_NOTES_BYTES);
        assert!(write_project_notes(&project.0, &oversized).is_err());
        assert_eq!(read_project_notes(&project.0).unwrap(), notes);
    }

    #[test]
    fn workspace_readers_block_hidden_credential_and_symlink_paths() {
        let project = TempProject::new();
        fs::write(project.0.join(".env"), "API_KEY=private\n").unwrap();
        fs::write(project.0.join("access-token.json"), "private\n").unwrap();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::write(project.0.join("src/visible.rs"), "pub fn visible() {}\n").unwrap();

        assert!(read_project_file(&project.0, ".env").is_err());
        assert!(read_project_file(&project.0, "access-token.json").is_err());
        assert_eq!(
            read_project_file(&project.0, "src/visible.rs").unwrap(),
            "pub fn visible() {}\n"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink("visible.rs", project.0.join("src/alias.rs")).unwrap();
            assert!(read_project_file(&project.0, "src/alias.rs").is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn project_notes_refuse_a_symlinked_localloop_directory() {
        use std::os::unix::fs::symlink;

        let project = TempProject::new();
        let outside = TempProject::new();
        symlink(&outside.0, project.0.join(".localloop")).unwrap();
        assert!(read_project_notes(&project.0).is_err());
        assert!(write_project_notes(&project.0, "private note").is_err());
        assert!(!outside.0.join("assistant_notes.md").exists());
    }

    #[test]
    fn lexical_search_returns_matching_line_with_path_and_line_number() {
        let project = TempProject::new();
        fs::write(
            project.0.join("src.rs"),
            "fn render() {}\nfn parse_config() {}\n",
        )
        .unwrap();
        let hits = search_project(&project.0, "parse config", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "src.rs");
        assert_eq!(hits[0].line, 2);
    }

    #[test]
    fn rust_ast_indexes_nested_modules_impls_traits_and_exact_definition_spans() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        let source = "pub mod nested {\n    pub struct Record { value: i32 }\n    pub trait Displayable {\n        fn display(&self) -> String;\n    }\n    impl Record {\n        pub fn new(value: i32) -> Self { Self { value } }\n    }\n    impl Displayable for Record {\n        fn display(&self) -> String { Record::new(self.value).value.to_string() }\n    }\n}\n";
        fs::write(project.0.join("src/lib.rs"), source).unwrap();
        let snapshot = scan_project(&project.0).unwrap();
        let index = build_code_symbol_index(&snapshot);

        let qualified = index
            .symbols
            .iter()
            .map(|symbol| symbol.qualified_name.as_str())
            .collect::<Vec<_>>();
        assert!(qualified.contains(&"crate::nested"));
        assert!(qualified.contains(&"crate::nested::Record"));
        assert!(qualified.contains(&"crate::nested::Displayable"));
        assert!(qualified.contains(&"crate::nested::Record::new"));
        assert!(qualified.contains(&"crate::nested::Displayable::display"));
        assert!(qualified.contains(&"crate::nested::Record as Displayable::display"));

        let record = index
            .symbols
            .iter()
            .find(|symbol| symbol.qualified_name == "crate::nested::Record")
            .unwrap();
        assert_eq!(record.path, "src/lib.rs");
        assert_eq!((record.line, record.column), (2, 15));
        assert_eq!(&source[record.start_byte..record.end_byte], "Record");
        assert_eq!(record.end_column - record.column, "Record".len());

        let constructor = index
            .symbols
            .iter()
            .find(|symbol| symbol.qualified_name == "crate::nested::Record::new")
            .unwrap();
        assert!(constructor.references > 0);
        assert!(constructor
            .reference_examples
            .iter()
            .any(|example| example.contains("Record::new at src/lib.rs:10:")));
    }

    #[test]
    fn rust_ast_resolves_external_module_file_paths_deterministically() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src/outer/inner")).unwrap();
        fs::write(project.0.join("src/lib.rs"), "pub mod outer;\n").unwrap();
        fs::write(
            project.0.join("src/outer.rs"),
            "pub mod inner;\npub struct Container;\n",
        )
        .unwrap();
        fs::write(
            project.0.join("src/outer/inner.rs"),
            "pub fn open_container() {}\n",
        )
        .unwrap();
        let index = build_code_symbol_index(&scan_project(&project.0).unwrap());
        let open = index
            .symbols
            .iter()
            .find(|symbol| symbol.name == "open_container")
            .unwrap();
        assert_eq!(open.qualified_name, "crate::outer::inner::open_container");
        assert_eq!(open.path, "src/outer/inner.rs");
    }

    #[test]
    fn malformed_rust_is_reported_and_never_falls_back_to_line_heuristics() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::write(project.0.join("src/broken.rs"), "pub struct Broken {\n").unwrap();
        fs::write(project.0.join("src/good.rs"), "pub fn valid() {}\n").unwrap();
        let index = build_code_symbol_index(&scan_project(&project.0).unwrap());
        assert_eq!(index.rust_parse_errors.len(), 1);
        assert_eq!(index.rust_parse_errors[0].0, "src/broken.rs");
        assert!(index.symbols.iter().any(|symbol| symbol.name == "valid"));
        assert!(!index.symbols.iter().any(|symbol| symbol.name == "Broken"));
    }

    #[test]
    fn rust_symbol_ranking_is_stable_and_prompt_symbols_obey_byte_budgets() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::write(
            project.0.join("src/z.rs"),
            "pub fn parse_config() {}\npub fn caller() { parse_config(); }\n",
        )
        .unwrap();
        fs::write(project.0.join("src/a.rs"), "pub fn parse_config() {}\n").unwrap();
        let index = build_code_symbol_index(&scan_project(&project.0).unwrap());
        let first = rank_code_symbols(&index, "fix parse_config")
            .iter()
            .map(|(symbol, _)| symbol.path.as_str())
            .collect::<Vec<_>>();
        let second = rank_code_symbols(&index, "fix parse_config")
            .iter()
            .map(|(symbol, _)| symbol.path.as_str())
            .collect::<Vec<_>>();
        assert_eq!(first, second);
        assert_eq!(first, vec!["src/a.rs", "src/z.rs"]);

        let context = matched_code_symbol_context(&index, "fix parse_config", 512);
        assert!(context.len() <= 512);
        assert!(context.contains("crate::a::parse_config"));
        assert!(matched_code_symbol_context(&index, "parse_config", 127).is_empty());
    }

    #[test]
    fn python_symbol_parser_recognizes_functions_and_classes() {
        assert_eq!(
            extract_python_symbol("async def read_config(path):"),
            Some(("function", "read_config".to_string()))
        );
        assert_eq!(
            extract_python_symbol("class Config(BaseConfig):"),
            Some(("class", "Config".to_string()))
        );
        assert_eq!(extract_python_symbol("# def commented_out():"), None);
        assert_eq!(extract_python_symbol("@decorator"), None);
        assert_eq!(
            extract_python_symbol("value = 'def not_a_function()'"),
            None
        );
    }

    #[test]
    fn javascript_typescript_parser_recognizes_common_declarations() {
        assert_eq!(
            extract_javascript_symbol("export async function loadClient() {}"),
            Some(("function", "loadClient".to_string()))
        );
        assert_eq!(
            extract_javascript_symbol("export const makeClient = (options) => options;"),
            Some(("function", "makeClient".to_string()))
        );
        assert_eq!(
            extract_javascript_symbol("interface ClientOptions {}"),
            Some(("interface", "ClientOptions".to_string()))
        );
        assert_eq!(
            extract_javascript_symbol("export type ClientResult<T> = T | null;"),
            Some(("type", "ClientResult".to_string()))
        );
        assert_eq!(
            extract_javascript_symbol("// function commented_out() {}"),
            None
        );
        assert_eq!(extract_javascript_symbol("const version = '1.0';"), None);
    }

    #[test]
    fn context_refresh_persists_bounded_rust_ast_and_non_rust_heuristics() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::write(
            project.0.join("src/lib.rs"),
            "// fn hidden() {}\n#[cfg(test)]\npub(crate) async fn build_index() {}\npub struct Record {}\nconst MAX_ROWS: usize = 10;\n",
        )
        .unwrap();
        fs::write(
            project.0.join("src/tool.py"),
            "# def hidden_python():\n@cache\nasync def read_config():\nclass Worker:\n",
        )
        .unwrap();
        fs::create_dir_all(project.0.join("web")).unwrap();
        fs::write(
            project.0.join("web/client.ts"),
            "// function hidden_client() {}\nexport async function loadClient() {}\nexport const makeClient = (options) => options;\ninterface ClientOptions {}\ntype ClientResult<T> = T | null;\n",
        )
        .unwrap();
        fs::write(
            project.0.join("web/server.mjs"),
            "export function startServer() {}\n",
        )
        .unwrap();

        let (_, context) = refresh_project_context(&project.0).unwrap();

        assert!(context.len() <= MAX_CONTEXT_FILE_BYTES);
        assert!(context.contains("## Code symbol map (Rust AST; other-language heuristics)"));
        assert!(context.contains("Recognized 10 definitions in 1 Rust source files and 3 Python/JavaScript/TypeScript heuristic files"));
        assert!(context.contains("`function` `crate::build_index`"));
        assert!(context.contains("`src/lib.rs` span `3:"));
        assert!(context.contains("`struct` `crate::Record`"));
        assert!(context.contains("`src/lib.rs` span `4:"));
        assert!(context.contains("`constant` `crate::MAX_ROWS`"));
        assert!(
            context.contains("`function` `read_config` — `src/tool.py:3` (heuristic, line-based)")
        );
        assert!(context.contains("`class` `Worker` — `src/tool.py:4` (heuristic, line-based)"));
        assert!(
            context.contains("`function` `loadClient` — `web/client.ts:2` (heuristic, line-based)")
        );
        assert!(
            context.contains("`function` `makeClient` — `web/client.ts:3` (heuristic, line-based)")
        );
        assert!(context
            .contains("`interface` `ClientOptions` — `web/client.ts:4` (heuristic, line-based)"));
        assert!(
            context.contains("`type` `ClientResult` — `web/client.ts:5` (heuristic, line-based)")
        );
        assert!(context
            .contains("`function` `startServer` — `web/server.mjs:1` (heuristic, line-based)"));
        assert!(!context.contains("hidden"));
        assert_eq!(
            read_project_file(&project.0, ".localloop/project_state.md").unwrap(),
            context
        );
    }

    #[test]
    fn rust_ast_symbol_map_obeys_its_output_byte_limit() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        let source = (0..100)
            .map(|index| format!("pub fn symbol_{index:03}() {{}}\n"))
            .collect::<String>();
        fs::write(project.0.join("src/lib.rs"), source).unwrap();
        let snapshot = scan_project(&project.0).unwrap();

        let (symbols, count) = format_code_symbol_map(&build_code_symbol_index(&snapshot));

        assert_eq!(count, 100);
        assert!(symbols.len() <= MAX_CODE_SYMBOL_MAP_BYTES);
        assert!(symbols.contains("symbol map shortened by scan or byte limit"));
    }

    #[test]
    fn relevant_context_is_deterministic_utf8_safe_and_bounded_for_tied_files() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join(".localloop")).unwrap();
        fs::write(project.0.join(".localloop/project_state.md"), "map\n").unwrap();
        fs::create_dir_all(project.0.join("a")).unwrap();
        fs::create_dir_all(project.0.join("b")).unwrap();
        fs::create_dir_all(project.0.join("z")).unwrap();
        fs::write(
            project.0.join("a/alpha.txt"),
            format!("shared amber\n{}", "é".repeat(300)),
        )
        .unwrap();
        fs::write(
            project.0.join("b/beta.txt"),
            format!("shared amber\n{}", "ø".repeat(300)),
        )
        .unwrap();
        fs::write(project.0.join("z/unrelated.txt"), "unrelated content only").unwrap();

        let budget = 1_250;
        let first = relevant_context(&project.0, "shared amber", budget).unwrap();
        let second = relevant_context(&project.0, "shared amber", budget).unwrap();

        assert_eq!(first, second);
        assert!(first.len() <= budget);
        assert!(std::str::from_utf8(first.as_bytes()).is_ok());
        assert!(!first.contains("z/unrelated.txt"));
        assert!(!first.contains("unrelated content only"));

        let alpha_position = first.find("### a/alpha.txt").unwrap();
        let beta_heading = "\n### b/beta.txt\n```\n";
        let beta_position = first.find(beta_heading).unwrap();
        assert!(alpha_position < beta_position);

        let beta_excerpt_start = beta_position + beta_heading.len();
        let beta_excerpt_end =
            beta_excerpt_start + first[beta_excerpt_start..].find("\n```\n").unwrap();
        let beta_excerpt = &first[beta_excerpt_start..beta_excerpt_end];
        assert!(beta_excerpt.ends_with('ø'));
    }

    #[test]
    fn prompt_context_stays_bounded_and_includes_relevant_file() {
        let project = TempProject::new();
        fs::write(project.0.join("README.md"), "Project documentation").unwrap();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::write(
            project.0.join("src/parser.rs"),
            "pub fn parse_config() {}\n",
        )
        .unwrap();
        refresh_project_context(&project.0).unwrap();
        let context = relevant_context(&project.0, "fix parse_config parser", 2_000).unwrap();
        assert!(context.len() <= 2_000);
        assert!(context.contains("src/parser.rs"));
        assert!(context.contains("## Matching code symbols (task-ranked)"));
        assert!(context.contains("`function` `crate::parser::parse_config`"));
        assert!(context.contains("`src/parser.rs` span `1:"));
    }
}
