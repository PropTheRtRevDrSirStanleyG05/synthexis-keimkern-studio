//! Low-RAM coding mechanisms before Orion-Synthexis experts (standalone).
//!
//! Stanley (2026-12-12): predictive / non-AI mechanisms specifically for
//! coding at low RAM, escalating to seeded experts only when needed.
//! Tiers: on-disk repo index (trigram + symbol graph + AST-summary cache),
//! diff-only context assembly, local n-gram/ROSA completion over the repo,
//! incremental affected-test selection, patch verification sandbox, LSP
//! client (rust-analyzer if present), streaming chunked edits, and build
//! cache awareness. Every structure is byte-accounted; files are streamed,
//! never whole-repo resident.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

pub fn hash64(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
pub fn rss_bytes() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<usize>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

#[derive(Clone, Debug, Default)]
pub struct FileEntry {
    pub path: String,
    pub bytes: u64,
    pub hash: u64,
    pub symbols: Vec<String>,
    pub defs: Vec<SymbolDef>,
    pub parser: &'static str,
    pub lang: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct AstSummary {
    pub hash: u64,
    pub symbols: Vec<String>,
    pub defs: Vec<SymbolDef>,
    pub parser: &'static str,
    pub brace_depth_max: usize,
    pub lines: usize,
    pub balanced: bool,
}

/// On-disk repo index: trigram postings + symbol graph + AST cache.
/// Resident form is compact (hashed trigrams, interned paths); source text
/// itself is never retained.
#[derive(Default)]
pub struct RepoIndex {
    pub root: PathBuf,
    pub files: Vec<FileEntry>,
    pub trigram: HashMap<u32, Vec<u32>>, // trigram hash -> file ids
    pub symbol_def: HashMap<String, Vec<u32>>, // symbol -> defining files
    pub symbol_refs: HashMap<String, usize>, // symbol -> reference count
    pub ast_cache: HashMap<String, AstSummary>,
    pub total_source_bytes: u64,
}
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "dist",
    "build",
];
const TEXT_EXT: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "go", "c", "h", "cpp", "hpp", "cc", "hh", "java",
    "kt", "swift", "rb", "md", "toml", "json", "yaml", "yml", "sh", "html", "css", "txt",
];
fn lang_of(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "rs" => "rust",
        "py" => "python",
        "ts" | "tsx" => "typescript",
        "js" | "jsx" => "javascript",
        "go" => "go",
        "c" | "h" => "c",
        "cpp" | "hpp" | "cc" | "hh" => "cpp",
        "java" => "java",
        "md" => "markdown",
        _ => "text",
    }
}
// ---------- Real symbol parsing (syn for Rust, tree-sitter elsewhere) ----------
// Heuristic line-prefix extraction is retained ONLY as fallback for
// unsupported languages, Android, feature-off builds, and parse failures.
// It missed impl/trait methods, nested items, decorated/annotated defs,
// C declarators, and invented symbols from comments/strings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SymbolDef {
    pub name: String,
    pub kind: &'static str,
    pub container: Option<String>,
    pub start_byte: usize,
    pub end_byte: usize,
    pub line: usize,       // 1-based
    pub column: usize,     // 0-based, bytes
    pub signature: String, // first source line of the definition, capped
}
impl SymbolDef {
    pub fn qualified(&self) -> String {
        match &self.container {
            Some(c) => format!("{c}::{}", self.name),
            None => self.name.clone(),
        }
    }
    fn resident(&self) -> usize {
        72 + self.name.len()
            + self.signature.len()
            + self.container.as_ref().map(|c| c.len() + 24).unwrap_or(0)
    }
}
fn signature_of(text: &str, start: usize) -> String {
    let slice = &text[start.min(text.len())..];
    let line = slice.lines().next().unwrap_or("").trim();
    let cut = line.find('{').map(|i| &line[..i]).unwrap_or(line).trim();
    cut.chars().take(160).collect()
}
fn line_col(text: &str, byte: usize) -> (usize, usize) {
    let upto = &text[..byte.min(text.len())];
    let line = upto.matches('\n').count() + 1;
    let col = upto.rfind('\n').map(|i| byte - i - 1).unwrap_or(byte);
    (line, col)
}
/// Fallback only. Kept public so benches can measure heuristic vs parser.
pub fn extract_symbols_heuristic(text: &str, lang: &str) -> Vec<String> {
    let keys: &[&str] = match lang {
        "rust" => &[
            "fn ", "struct ", "enum ", "trait ", "impl ", "const ", "static ", "type ", "mod ",
        ],
        "python" => &["def ", "class "],
        "go" => &["func ", "type "],
        _ => &["function ", "class ", "const ", "def ", "fn "],
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut t = line.trim_start();
        loop {
            let stripped = [
                "pub ",
                "pub(crate) ",
                "async ",
                "unsafe ",
                "export ",
                "default ",
                "abstract ",
                "final ",
            ]
            .iter()
            .find_map(|p| t.strip_prefix(p));
            match stripped {
                Some(s) => t = s.trim_start(),
                None => break,
            }
        }
        for k in keys {
            if let Some(rest) = t.strip_prefix(k) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    out.push(name);
                }
                break;
            }
        }
    }
    out.sort();
    out.dedup();
    out
}
fn heuristic_defs(text: &str, lang: &str) -> Vec<SymbolDef> {
    extract_symbols_heuristic(text, lang)
        .into_iter()
        .map(|name| {
            let start = text.find(&name).unwrap_or(0);
            let (line, column) = line_col(text, start);
            SymbolDef {
                signature: signature_of(text, start),
                name,
                kind: "symbol",
                container: None,
                start_byte: start,
                end_byte: start,
                line,
                column,
            }
        })
        .collect()
}

// --- Rust via syn (already a dependency for workspace.rs) ---
fn syn_def(
    text: &str,
    kind: &'static str,
    ident: &syn::Ident,
    container: Option<String>,
    item_start: usize,
) -> SymbolDef {
    let span = ident.span();
    let (line, column) = (span.start().line, span.start().column);
    // Byte offset of the identifier: scan from item start for the name.
    let name = ident.to_string().trim_start_matches("r#").to_string();
    let start = text[item_start.min(text.len())..]
        .find(&name)
        .map(|i| item_start + i)
        .unwrap_or(item_start);
    // Signature from the segment containing the name (handles
    // `impl W { pub fn spin(..) }` on one line).
    let line_start = text[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let seg = text[line_start..start]
        .rfind(['{', ';', '}'])
        .map(|i| line_start + i + 1)
        .unwrap_or(line_start);
    SymbolDef {
        end_byte: start + name.len(),
        signature: signature_of(text, seg.max(item_start.min(seg + 1))),
        name,
        kind,
        container,
        start_byte: start,
        line,
        column,
    }
}
fn syn_items(
    text: &str,
    items: &[syn::Item],
    container: Option<String>,
    out: &mut Vec<SymbolDef>,
    line_starts: &[usize],
) {
    // Item byte offset approximated from its first ident span line start;
    // signature slice is taken from there (good enough, capped).
    let off = |line: usize| {
        line_starts
            .get(line.saturating_sub(1))
            .copied()
            .unwrap_or(0)
    };
    for item in items {
        match item {
            syn::Item::Fn(i) => out.push(syn_def(
                text,
                "fn",
                &i.sig.ident,
                container.clone(),
                off(i.sig.ident.span().start().line),
            )),
            syn::Item::Struct(i) => out.push(syn_def(
                text,
                "struct",
                &i.ident,
                container.clone(),
                off(i.ident.span().start().line),
            )),
            syn::Item::Enum(i) => {
                out.push(syn_def(
                    text,
                    "enum",
                    &i.ident,
                    container.clone(),
                    off(i.ident.span().start().line),
                ));
                for v in &i.variants {
                    out.push(syn_def(
                        text,
                        "variant",
                        &v.ident,
                        Some(i.ident.to_string()),
                        off(v.ident.span().start().line),
                    ));
                }
            }
            syn::Item::Trait(i) => {
                out.push(syn_def(
                    text,
                    "trait",
                    &i.ident,
                    container.clone(),
                    off(i.ident.span().start().line),
                ));
                let c = Some(i.ident.to_string());
                for m in &i.items {
                    match m {
                        syn::TraitItem::Fn(f) => out.push(syn_def(
                            text,
                            "method",
                            &f.sig.ident,
                            c.clone(),
                            off(f.sig.ident.span().start().line),
                        )),
                        syn::TraitItem::Const(k) => out.push(syn_def(
                            text,
                            "const",
                            &k.ident,
                            c.clone(),
                            off(k.ident.span().start().line),
                        )),
                        syn::TraitItem::Type(t) => out.push(syn_def(
                            text,
                            "type",
                            &t.ident,
                            c.clone(),
                            off(t.ident.span().start().line),
                        )),
                        _ => {}
                    }
                }
            }
            syn::Item::Impl(i) => {
                let type_name = match &*i.self_ty {
                    syn::Type::Path(p) => p
                        .path
                        .segments
                        .last()
                        .map(|s| s.ident.to_string())
                        .unwrap_or_else(|| "impl".into()),
                    _ => "impl".into(),
                };
                let cname = match &i.trait_ {
                    Some((_, p, _)) => format!(
                        "{} as {}",
                        type_name,
                        p.segments
                            .last()
                            .map(|s| s.ident.to_string())
                            .unwrap_or_default()
                    ),
                    None => type_name,
                };
                let c = Some(cname);
                for m in &i.items {
                    match m {
                        syn::ImplItem::Fn(f) => out.push(syn_def(
                            text,
                            "method",
                            &f.sig.ident,
                            c.clone(),
                            off(f.sig.ident.span().start().line),
                        )),
                        syn::ImplItem::Const(k) => out.push(syn_def(
                            text,
                            "const",
                            &k.ident,
                            c.clone(),
                            off(k.ident.span().start().line),
                        )),
                        syn::ImplItem::Type(t) => out.push(syn_def(
                            text,
                            "type",
                            &t.ident,
                            c.clone(),
                            off(t.ident.span().start().line),
                        )),
                        _ => {}
                    }
                }
            }
            syn::Item::Const(i) => out.push(syn_def(
                text,
                "const",
                &i.ident,
                container.clone(),
                off(i.ident.span().start().line),
            )),
            syn::Item::Static(i) => out.push(syn_def(
                text,
                "static",
                &i.ident,
                container.clone(),
                off(i.ident.span().start().line),
            )),
            syn::Item::Type(i) => out.push(syn_def(
                text,
                "type",
                &i.ident,
                container.clone(),
                off(i.ident.span().start().line),
            )),
            syn::Item::Union(i) => out.push(syn_def(
                text,
                "union",
                &i.ident,
                container.clone(),
                off(i.ident.span().start().line),
            )),
            syn::Item::TraitAlias(i) => out.push(syn_def(
                text,
                "trait",
                &i.ident,
                container.clone(),
                off(i.ident.span().start().line),
            )),
            syn::Item::Macro(i) => {
                if let Some(id) = &i.ident {
                    out.push(syn_def(
                        text,
                        "macro",
                        id,
                        container.clone(),
                        off(id.span().start().line),
                    ));
                }
            }
            syn::Item::Mod(i) => {
                out.push(syn_def(
                    text,
                    "mod",
                    &i.ident,
                    container.clone(),
                    off(i.ident.span().start().line),
                ));
                if let Some((_, nested)) = &i.content {
                    let c = Some(match &container {
                        Some(p) => format!("{p}::{}", i.ident),
                        None => i.ident.to_string(),
                    });
                    syn_items(text, nested, c, out, line_starts);
                }
            }
            _ => {}
        }
    }
}
fn extract_rust_syn(text: &str) -> Option<Vec<SymbolDef>> {
    let file = syn::parse_file(text).ok()?;
    let mut line_starts = vec![0usize];
    for (i, b) in text.bytes().enumerate() {
        if b == b'\n' {
            line_starts.push(i + 1);
        }
    }
    let mut out = Vec::new();
    syn_items(text, &file.items, None, &mut out, &line_starts);
    Some(out)
}

// --- Other languages via tree-sitter (feature-gated, desktop) ---
#[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
fn ts_language(lang: &str, path_ext: &str) -> Option<tree_sitter::Language> {
    Some(match lang {
        "python" => tree_sitter_python::LANGUAGE.into(),
        "javascript" => tree_sitter_javascript::LANGUAGE.into(),
        "typescript" => {
            if path_ext == "tsx" {
                tree_sitter_typescript::LANGUAGE_TSX.into()
            } else {
                tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
            }
        }
        "go" => tree_sitter_go::LANGUAGE.into(),
        "c" => tree_sitter_c::LANGUAGE.into(),
        "cpp" => tree_sitter_cpp::LANGUAGE.into(),
        "java" => tree_sitter_java::LANGUAGE.into(),
        _ => return None,
    })
}
#[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
fn ts_kind(node_kind: &str) -> Option<&'static str> {
    Some(match node_kind {
        "function_definition" | "function_declaration" => "fn",
        "method_definition" | "method_declaration" | "constructor_declaration" => "method",
        "class_definition"
        | "class_declaration"
        | "class_specifier"
        | "abstract_class_declaration" => "class",
        "interface_declaration" => "interface",
        "enum_declaration" | "enum_specifier" => "enum",
        "struct_specifier" => "struct",
        "union_specifier" => "union",
        "type_alias_declaration" | "type_definition" | "type_spec" => "type",
        "record_declaration" => "record",
        "const_spec" => "const",
        "var_spec" => "var",
        _ => return None,
    })
}
#[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
fn ts_name<'a>(node: tree_sitter::Node<'a>, text: &'a str) -> Option<String> {
    if let Some(n) = node.child_by_field_name("name") {
        return Some(n.utf8_text(text.as_bytes()).ok()?.to_string());
    }
    // C/C++ declarators: descend to the innermost identifier.
    if let Some(d) = node.child_by_field_name("declarator") {
        let mut cur = d;
        loop {
            match cur.kind() {
                "identifier" | "field_identifier" | "type_identifier" | "qualified_identifier" => {
                    return Some(
                        cur.utf8_text(text.as_bytes())
                            .ok()?
                            .rsplit("::")
                            .next()
                            .unwrap_or("")
                            .to_string(),
                    )
                }
                _ => {
                    let next = cur.child_by_field_name("declarator").or_else(|| {
                        (0..cur.child_count())
                            .filter_map(|i| cur.child(i))
                            .find(|c| c.kind().contains("declarator"))
                    });
                    match next {
                        Some(n) => cur = n,
                        None => break,
                    }
                }
            }
        }
    }
    None
}
#[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
fn ts_walk(
    node: tree_sitter::Node,
    text: &str,
    container: Option<String>,
    out: &mut Vec<SymbolDef>,
) {
    let mut child_container = container.clone();
    let kind = node.kind();
    // JS/TS const arrow functions / function expressions bound to a name.
    let is_var_fn = kind == "variable_declarator"
        && node
            .child_by_field_name("value")
            .map(|v| {
                matches!(
                    v.kind(),
                    "arrow_function" | "function_expression" | "function" | "generator_function"
                )
            })
            .unwrap_or(false);
    if is_var_fn || ts_kind(kind).is_some() {
        if let Some(name) = ts_name(node, text) {
            if !name.is_empty() {
                let start = node.start_byte();
                let (line, column) = line_col(text, start);
                out.push(SymbolDef {
                    signature: signature_of(text, start),
                    kind: if is_var_fn {
                        "fn"
                    } else {
                        ts_kind(kind).unwrap()
                    },
                    container: container.clone(),
                    start_byte: start,
                    end_byte: node.end_byte(),
                    line,
                    column,
                    name: name.clone(),
                });
                if matches!(
                    ts_kind(kind),
                    Some("class")
                        | Some("interface")
                        | Some("enum")
                        | Some("struct")
                        | Some("record")
                ) {
                    child_container = Some(name);
                }
            }
        }
    }
    // C/C++ function definitions hide the name in the declarator and the
    // node kind is function_definition (handled above); plain declarations
    // of functions (prototypes) count too.
    if kind == "declaration" {
        if let Some(d) = node.child_by_field_name("declarator") {
            if d.kind() == "function_declarator" {
                if let Some(name) = ts_name(node, text) {
                    let start = node.start_byte();
                    let (line, column) = line_col(text, start);
                    out.push(SymbolDef {
                        signature: signature_of(text, start),
                        kind: "fn",
                        container: container.clone(),
                        start_byte: start,
                        end_byte: node.end_byte(),
                        line,
                        column,
                        name,
                    });
                }
            }
        }
    }
    for i in 0..node.child_count() {
        if let Some(child) = node.child(i) {
            ts_walk(child, text, child_container.clone(), out);
        }
    }
}
#[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
fn extract_tree_sitter(text: &str, lang: &str, ext: &str) -> Option<Vec<SymbolDef>> {
    let language = ts_language(lang, ext)?;
    let mut parser = tree_sitter::Parser::new();
    parser.set_language(&language).ok()?;
    let tree = parser.parse(text, None)?;
    let mut out = Vec::new();
    ts_walk(tree.root_node(), text, None, &mut out);
    Some(out)
}
#[cfg(not(all(feature = "tree-sitter-symbols", not(target_os = "android"))))]
fn extract_tree_sitter(_text: &str, _lang: &str, _ext: &str) -> Option<Vec<SymbolDef>> {
    None
}

/// Real extraction. Returns (defs, parser_name). Parser is "syn",
/// "tree-sitter", or "heuristic" (fallback: unsupported/parse failure).
pub fn extract_symbol_defs(text: &str, lang: &str, ext: &str) -> (Vec<SymbolDef>, &'static str) {
    if lang == "rust" {
        if let Some(defs) = extract_rust_syn(text) {
            return (defs, "syn");
        }
    } else if let Some(defs) = extract_tree_sitter(text, lang, ext) {
        return (defs, "tree-sitter");
    }
    (heuristic_defs(text, lang), "heuristic")
}

pub fn ast_summary(text: &str, lang: &str) -> AstSummary {
    ast_summary_ext(text, lang, "")
}
pub fn ast_summary_ext(text: &str, lang: &str, ext: &str) -> AstSummary {
    let (mut d, mut mx) = (0i64, 0usize);
    for c in text.chars() {
        match c {
            '{' | '(' | '[' => {
                d += 1;
                mx = mx.max(d as usize);
            }
            '}' | ')' | ']' => d -= 1,
            _ => {}
        }
    }
    let (defs, parser) = extract_symbol_defs(text, lang, ext);
    let mut symbols: Vec<String> = defs.iter().map(|d| d.name.clone()).collect();
    symbols.sort();
    symbols.dedup();
    AstSummary {
        hash: hash64(text.as_bytes()),
        symbols,
        defs,
        parser,
        brace_depth_max: mx,
        lines: text.lines().count(),
        balanced: d == 0,
    }
}

impl RepoIndex {
    /// Stream the tree file-by-file (64 KiB chunks); cap per-file bytes so a
    /// giant generated file cannot blow RAM. Index only, no source retained.
    pub fn build(root: &Path, max_file_bytes: u64) -> std::io::Result<Self> {
        let mut idx = RepoIndex {
            root: root.to_path_buf(),
            ..Default::default()
        };
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let rd = match std::fs::read_dir(&dir) {
                Ok(r) => r,
                Err(_) => continue,
            };
            for e in rd.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                if p.is_dir() {
                    if !SKIP_DIRS.contains(&name.as_str()) {
                        stack.push(p);
                    }
                    continue;
                }
                let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
                if !TEXT_EXT.contains(&ext) {
                    continue;
                }
                let meta = match e.metadata() {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                if meta.len() > max_file_bytes {
                    continue;
                }
                // Streamed read in chunks, assembled only per-file then dropped.
                let mut buf = Vec::with_capacity(meta.len() as usize);
                if let Ok(mut f) = std::fs::File::open(&p) {
                    let mut chunk = [0u8; 65536];
                    loop {
                        match f.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                            Err(_) => break,
                        }
                    }
                }
                let text = String::from_utf8_lossy(&buf);
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .to_string();
                let lang = lang_of(&p);
                let fid = idx.files.len() as u32;
                let ast = ast_summary_ext(&text, lang, ext);
                for s in &ast.symbols {
                    idx.symbol_def.entry(s.clone()).or_default().push(fid);
                }
                // Symbol reference counts: one token pass per file.
                {
                    let mut counts: HashMap<&str, usize> = HashMap::new();
                    for tok in text.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
                        if !tok.is_empty() {
                            *counts.entry(tok).or_insert(0) += 1;
                        }
                    }
                    for s in &ast.symbols {
                        let defs_here = ast.defs.iter().filter(|d| &d.name == s).count();
                        *idx.symbol_refs.entry(s.clone()).or_insert(0) += counts
                            .get(s.as_str())
                            .copied()
                            .unwrap_or(0)
                            .saturating_sub(defs_here);
                    }
                }
                // Trigram postings over lowercased bytes, dedup per file.
                let lower: Vec<u8> = text.bytes().map(|b| b.to_ascii_lowercase()).collect();
                let mut seen = HashSet::new();
                for w in lower.windows(3) {
                    let h = ((w[0] as u32) << 16) | ((w[1] as u32) << 8) | w[2] as u32;
                    if seen.insert(h) {
                        idx.trigram.entry(h).or_default().push(fid);
                    }
                }
                idx.total_source_bytes += meta.len();
                idx.ast_cache.insert(rel.clone(), ast.clone());
                idx.files.push(FileEntry {
                    path: rel,
                    bytes: meta.len(),
                    hash: ast.hash,
                    symbols: ast.symbols,
                    defs: ast.defs,
                    parser: ast.parser,
                    lang,
                });
            }
        }
        Ok(idx)
    }
    pub fn resident_bytes(&self) -> usize {
        let tri: usize = self.trigram.iter().map(|(_, v)| 16 + v.len() * 4).sum();
        let files: usize = self
            .files
            .iter()
            .map(|f| {
                64 + f.path.len()
                    + f.symbols.iter().map(|s| s.len() + 24).sum::<usize>()
                    + f.defs.iter().map(|d| d.resident()).sum::<usize>()
            })
            .sum();
        let sym: usize = self
            .symbol_def
            .iter()
            .map(|(k, v)| k.len() + 24 + v.len() * 4)
            .sum();
        tri + files + sym
    }
    /// Trigram search: intersect postings, verify by streaming candidates.
    pub fn search(&self, query: &str, limit: usize) -> Vec<(String, usize)> {
        let q: Vec<u8> = query.bytes().map(|b| b.to_ascii_lowercase()).collect();
        if q.len() < 3 {
            return vec![];
        }
        let mut cand: Option<HashSet<u32>> = None;
        for w in q.windows(3) {
            let h = ((w[0] as u32) << 16) | ((w[1] as u32) << 8) | w[2] as u32;
            let post: HashSet<u32> = self
                .trigram
                .get(&h)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .collect();
            cand = Some(match cand {
                None => post,
                Some(c) => c.intersection(&post).cloned().collect(),
            });
            if cand.as_ref().map(|c| c.is_empty()).unwrap_or(false) {
                break;
            }
        }
        let mut out = Vec::new();
        for fid in cand.unwrap_or_default() {
            let f = &self.files[fid as usize];
            if let Ok(text) = std::fs::read_to_string(self.root.join(&f.path)) {
                let n = text.to_lowercase().matches(&query.to_lowercase()).count();
                if n > 0 {
                    out.push((f.path.clone(), n));
                }
            }
            if out.len() >= limit * 4 {
                break;
            }
        }
        out.sort_by(|a, b| b.1.cmp(&a.1));
        out.truncate(limit);
        out
    }
    pub fn definition(&self, symbol: &str) -> Vec<String> {
        self.symbol_def
            .get(symbol)
            .map(|v| {
                v.iter()
                    .map(|&i| self.files[i as usize].path.clone())
                    .collect()
            })
            .unwrap_or_default()
    }
    /// Detailed definitions: (path, def) with kind/span/signature.
    pub fn definitions(&self, symbol: &str) -> Vec<(String, SymbolDef)> {
        let mut out = Vec::new();
        for f in &self.files {
            for d in &f.defs {
                if d.name == symbol {
                    out.push((f.path.clone(), d.clone()));
                }
            }
        }
        out
    }
    pub fn parser_counts(&self) -> HashMap<&'static str, usize> {
        let mut m = HashMap::new();
        for f in &self.files {
            *m.entry(f.parser).or_insert(0) += 1;
        }
        m
    }
    /// Serialize compactly to disk (paths, hashes, symbols, postings).
    pub fn save(&self, path: &Path) -> std::io::Result<usize> {
        let mut s = String::new();
        s.push_str(&format!(
            "KEIMIDX2 {} {}\n",
            self.files.len(),
            self.total_source_bytes
        ));
        for f in &self.files {
            s.push_str(&format!(
                "F\t{}\t{}\t{:x}\t{}\t{}\t{}\n",
                f.path,
                f.bytes,
                f.hash,
                f.symbols.join(","),
                f.lang,
                f.parser
            ));
            for d in &f.defs {
                let esc = |x: &str| {
                    x.replace('\\', "\\\\")
                        .replace('\t', " ")
                        .replace('\n', " ")
                };
                s.push_str(&format!(
                    "D\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    f.path,
                    esc(&d.name),
                    d.kind,
                    esc(d.container.as_deref().unwrap_or("")),
                    d.start_byte,
                    d.end_byte,
                    d.line,
                    esc(&d.signature)
                ));
            }
        }
        for (h, post) in &self.trigram {
            s.push_str(&format!(
                "T\t{:x}\t{}\n",
                h,
                post.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
        std::fs::write(path, &s)?;
        Ok(s.len())
    }
    pub fn load(root: &Path, path: &Path) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut idx = RepoIndex {
            root: root.to_path_buf(),
            ..Default::default()
        };
        for line in text.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            match parts.first().copied() {
                Some("F") if parts.len() >= 5 => {
                    let fid = idx.files.len() as u32;
                    let symbols: Vec<String> = if parts[4].is_empty() {
                        vec![]
                    } else {
                        parts[4].split(',').map(|x| x.to_string()).collect()
                    };
                    for s in &symbols {
                        idx.symbol_def.entry(s.clone()).or_default().push(fid);
                    }
                    let lang: &'static str = match parts.get(5).copied() {
                        Some("rust") => "rust",
                        Some("python") => "python",
                        Some("typescript") => "typescript",
                        Some("javascript") => "javascript",
                        Some("go") => "go",
                        Some("c") => "c",
                        Some("cpp") => "cpp",
                        Some("java") => "java",
                        _ => "text",
                    };
                    let parser: &'static str = match parts.get(6).copied() {
                        Some("syn") => "syn",
                        Some("tree-sitter") => "tree-sitter",
                        _ => "heuristic",
                    };
                    idx.files.push(FileEntry {
                        path: parts[1].into(),
                        bytes: parts[2].parse().unwrap_or(0),
                        hash: u64::from_str_radix(parts[3], 16).unwrap_or(0),
                        symbols,
                        defs: Vec::new(),
                        parser,
                        lang,
                    });
                }
                Some("D") if parts.len() >= 9 => {
                    if let Some(f) = idx.files.iter_mut().find(|f| f.path == parts[1]) {
                        let kind: &'static str = match parts[3] {
                            "fn" => "fn",
                            "method" => "method",
                            "struct" => "struct",
                            "enum" => "enum",
                            "trait" => "trait",
                            "class" => "class",
                            "interface" => "interface",
                            "const" => "const",
                            "static" => "static",
                            "type" => "type",
                            "mod" => "mod",
                            "macro" => "macro",
                            "variant" => "variant",
                            "union" => "union",
                            "record" => "record",
                            "var" => "var",
                            _ => "symbol",
                        };
                        f.defs.push(SymbolDef {
                            name: parts[2].to_string(),
                            kind,
                            container: if parts[4].is_empty() {
                                None
                            } else {
                                Some(parts[4].to_string())
                            },
                            start_byte: parts[5].parse().unwrap_or(0),
                            end_byte: parts[6].parse().unwrap_or(0),
                            line: parts[7].parse().unwrap_or(0),
                            column: 0,
                            signature: parts[8].to_string(),
                        });
                    }
                }
                Some("T") if parts.len() >= 3 => {
                    if let Ok(h) = u32::from_str_radix(parts[1], 16) {
                        idx.trigram.insert(
                            h,
                            parts[2].split(',').filter_map(|x| x.parse().ok()).collect(),
                        );
                    }
                }
                _ => {}
            }
        }
        Ok(idx)
    }
    /// Incremental refresh: re-hash files, report changed (AST cache reuse).
    pub fn changed_files(&self) -> Vec<String> {
        self.files
            .iter()
            .filter(|f| {
                std::fs::read(self.root.join(&f.path))
                    .map(|b| hash64(&b) != f.hash)
                    .unwrap_or(true)
            })
            .map(|f| f.path.clone())
            .collect()
    }
}

// ---------- Diff-only context assembly ----------
#[derive(Clone, Debug, Default)]
pub struct DiffContext {
    pub changed_files: Vec<String>,
    pub context: String,
    pub bytes: usize,
    pub symbols_touched: Vec<String>,
}
pub fn parse_diff_files(diff: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("+++ b/") {
            let f = rest.trim().to_string();
            if f != "/dev/null" && !out.contains(&f) {
                out.push(f);
            }
        } else if let Some(rest) = line.strip_prefix("diff --git a/") {
            if let Some(f) = rest.split_whitespace().next() {
                if !out.contains(&f.to_string()) {
                    out.push(f.to_string());
                }
            }
        }
    }
    out
}
/// Assemble expert context from diff + touched symbol definitions only,
/// hard byte budget. This is what keeps expert context (and RAM) small.
pub fn diff_context(idx: &RepoIndex, diff: &str, budget: usize) -> DiffContext {
    let changed = parse_diff_files(diff);
    let mut ctx = String::new();
    ctx.push_str("## Diff\n");
    ctx.push_str(&diff.chars().take(budget / 2).collect::<String>());
    let mut touched = Vec::new();
    for f in &changed {
        if let Some(entry) = idx.files.iter().find(|e| &e.path == f) {
            for s in &entry.symbols {
                if diff.contains(s.as_str()) && !touched.contains(s) {
                    touched.push(s.clone());
                }
            }
        }
    }
    ctx.push_str("\n## Touched symbol definitions (files)\n");
    for s in &touched {
        let defs = idx.definitions(s);
        if defs.is_empty() {
            ctx.push_str(&format!(
                "- {} defined in {:?} (refs {})\n",
                s,
                idx.definition(s),
                idx.symbol_refs.get(s).copied().unwrap_or(0)
            ));
        }
        for (path, d) in defs.iter().take(4) {
            ctx.push_str(&format!(
                "- {} {} {}:{} (refs {}) {}\n",
                d.kind,
                d.qualified(),
                path,
                d.line,
                idx.symbol_refs.get(s).copied().unwrap_or(0),
                d.signature
            ));
        }
    }
    ctx.push_str("\n## Related files (trigram)\n");
    for s in touched.iter().take(5) {
        for (f, n) in idx.search(s, 3) {
            ctx.push_str(&format!("- {} ({} hits for {})\n", f, n, s));
        }
    }
    if ctx.len() > budget {
        ctx.truncate(budget);
    }
    DiffContext {
        bytes: ctx.len(),
        changed_files: changed,
        context: ctx,
        symbols_touched: touched,
    }
}

// ---------- Incremental affected-test selection ----------
#[derive(Clone, Debug, Default)]
pub struct TestSelection {
    pub tests: Vec<String>,
    pub command: String,
    pub reason: String,
}
pub fn affected_tests(idx: &RepoIndex, changed: &[String]) -> TestSelection {
    let stems: Vec<String> = changed
        .iter()
        .map(|f| {
            Path::new(f)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default()
        })
        .collect();
    let mut tests = Vec::new();
    for f in &idx.files {
        let is_test =
            f.path.contains("test") || f.path.starts_with("tests/") || f.path.contains("/tests/");
        if !is_test {
            continue;
        }
        // Test file matches changed stem, or references a touched symbol.
        let stem_hit = stems
            .iter()
            .any(|s| !s.is_empty() && f.path.contains(s.as_str()));
        let sym_hit = changed.iter().any(|c| {
            idx.files
                .iter()
                .find(|e| &e.path == c)
                .map(|e| {
                    e.symbols.iter().any(|s| {
                        std::fs::read_to_string(idx.root.join(&f.path))
                            .map(|t| t.contains(s.as_str()))
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false)
        });
        if stem_hit || sym_hit {
            tests.push(f.path.clone());
        }
    }
    // Rust unit tests live in-module: changed .rs files select their module.
    let mut filters: Vec<String> = stems.clone();
    filters.sort();
    filters.dedup();
    let command = if filters.is_empty() {
        "cargo test --lib".into()
    } else {
        format!("cargo test --lib -- {}", filters.join(" "))
    };
    TestSelection {
        reason: format!(
            "{} changed file(s) -> {} test file(s)",
            changed.len(),
            tests.len()
        ),
        tests,
        command,
    }
}

// ---------- Local completion: n-gram + ROSA suffix over repo ----------
pub struct LocalCompletion {
    pub trigram_next: HashMap<(String, String), HashMap<String, usize>>,
    pub corpus_tokens: Vec<String>,
    pub vocab: usize,
}
fn code_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if !c.is_whitespace() {
                out.push(c.to_string());
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
impl LocalCompletion {
    /// Build from index files, streamed, token cap for RAM bound.
    pub fn build(idx: &RepoIndex, max_tokens: usize) -> Self {
        let mut map: HashMap<(String, String), HashMap<String, usize>> = HashMap::new();
        let mut corpus = Vec::new();
        for f in &idx.files {
            if corpus.len() >= max_tokens {
                break;
            }
            if let Ok(text) = std::fs::read_to_string(idx.root.join(&f.path)) {
                let toks = code_tokens(&text);
                for w in toks.windows(3) {
                    *map.entry((w[0].clone(), w[1].clone()))
                        .or_default()
                        .entry(w[2].clone())
                        .or_insert(0) += 1;
                }
                corpus.extend(
                    toks.into_iter()
                        .take(max_tokens.saturating_sub(corpus.len())),
                );
            }
        }
        let vocab = corpus.iter().collect::<HashSet<_>>().len();
        LocalCompletion {
            trigram_next: map,
            corpus_tokens: corpus,
            vocab,
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.corpus_tokens
            .iter()
            .map(|t| t.len() + 24)
            .sum::<usize>()
            + self
                .trigram_next
                .iter()
                .map(|(k, v)| {
                    k.0.len() + k.1.len() + 48 + v.iter().map(|(t, _)| t.len() + 32).sum::<usize>()
                })
                .sum::<usize>()
    }
    /// ROSA-style: longest suffix of prefix found in corpus -> continuation;
    /// falls back to trigram argmax. Returns (completion, confidence).
    pub fn complete(&self, prefix: &str, max_tokens: usize) -> Option<(String, f32)> {
        let pt = code_tokens(prefix);
        if pt.len() < 2 {
            return None;
        }
        // Longest suffix match (ROSA), bounded scan.
        for len in (2..=pt.len().min(8)).rev() {
            let suffix = &pt[pt.len() - len..];
            let mut best: Option<usize> = None;
            if self.corpus_tokens.len() > len {
                for i in 0..self.corpus_tokens.len() - len {
                    if &self.corpus_tokens[i..i + len] == suffix {
                        best = Some(i + len);
                        break;
                    }
                }
            }
            if let Some(start) = best {
                let cont: Vec<&str> = self.corpus_tokens[start..]
                    .iter()
                    .take(max_tokens)
                    .map(|s| s.as_str())
                    .collect();
                if !cont.is_empty() {
                    return Some((cont.join(" "), (0.4 + len as f32 / 10.0).min(0.95)));
                }
            }
        }
        let key = (pt[pt.len() - 2].clone(), pt[pt.len() - 1].clone());
        self.trigram_next.get(&key).and_then(|m| {
            let total: usize = m.values().sum();
            m.iter()
                .max_by_key(|(_, &c)| c)
                .map(|(t, &c)| (t.clone(), c as f32 / total.max(1) as f32))
        })
    }
}

// ---------- Patch verification sandbox ----------
#[derive(Clone, Debug, Default)]
pub struct PatchVerdict {
    pub applies: bool,
    pub balanced: bool,
    pub detail: String,
    pub latency_ms: u128,
}
/// Verify a unified diff applies cleanly (git apply --check in repo, no
/// mutation) and touched files stay brace-balanced after a dry mental apply
/// approximated by diff +/- brace delta. Never executes patched code here;
/// test execution is the caller's explicit, selected step.
pub fn verify_patch(root: &Path, patch: &str) -> PatchVerdict {
    let t0 = Instant::now();
    let mut child = match Command::new("git")
        .args(["apply", "--check", "--whitespace=nowarn", "-"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return PatchVerdict {
                applies: false,
                balanced: false,
                detail: format!("git unavailable: {e}"),
                latency_ms: t0.elapsed().as_millis(),
            }
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(patch.as_bytes());
    }
    let out = child.wait_with_output();
    let (applies, detail) = match out {
        Ok(o) if o.status.success() => (true, "applies cleanly".into()),
        Ok(o) => (
            false,
            String::from_utf8_lossy(&o.stderr)
                .lines()
                .next()
                .unwrap_or("does not apply")
                .to_string(),
        ),
        Err(e) => (false, e.to_string()),
    };
    let mut delta = 0i64;
    for line in patch.lines() {
        if line.starts_with('+') && !line.starts_with("+++") {
            delta += line.matches('{').count() as i64 - line.matches('}').count() as i64;
        } else if line.starts_with('-') && !line.starts_with("---") {
            delta -= line.matches('{').count() as i64 - line.matches('}').count() as i64;
        }
    }
    PatchVerdict {
        applies,
        balanced: delta == 0,
        detail,
        latency_ms: t0.elapsed().as_millis(),
    }
}
/// Run selected tests with timeout via `timeout` if present; returns tail.
pub fn run_selected_tests(root: &Path, command: &str, timeout_s: u64) -> Result<String, String> {
    let out = Command::new("timeout")
        .arg(timeout_s.to_string())
        .arg("bash")
        .arg("-lc")
        .arg(command)
        .current_dir(root)
        .output()
        .map_err(|e| format!("spawn: {e}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let tail: String = text
        .lines()
        .rev()
        .take(20)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n");
    if out.status.success() {
        Ok(tail)
    } else {
        Err(tail)
    }
}

// ---------- LSP integration (rust-analyzer, graceful absence) ----------
pub struct LspClient {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    next_id: u64,
}
impl LspClient {
    pub fn start_rust_analyzer() -> Result<Self, String> {
        let mut child = Command::new("rust-analyzer")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("rust-analyzer unavailable: {e}"))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        Ok(LspClient {
            child,
            stdin,
            stdout,
            next_id: 1,
        })
    }
    fn send(&mut self, body: &str) -> Result<(), String> {
        write!(self.stdin, "Content-Length: {}\r\n\r\n{}", body.len(), body)
            .map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())
    }
    fn recv(&mut self) -> Result<String, String> {
        let mut len = 0usize;
        loop {
            let mut line = String::new();
            if self
                .stdout
                .read_line(&mut line)
                .map_err(|e| e.to_string())?
                == 0
            {
                return Err("lsp eof".into());
            }
            if line.trim().is_empty() {
                break;
            }
            if let Some(v) = line.trim().strip_prefix("Content-Length:") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
        let mut buf = vec![0u8; len];
        self.stdout
            .read_exact(&mut buf)
            .map_err(|e| e.to_string())?;
        Ok(String::from_utf8_lossy(&buf).to_string())
    }
    pub fn request(&mut self, method: &str, params_json: &str) -> Result<String, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":\"{}\",\"params\":{}}}",
            id, method, params_json
        ))?;
        // Skip notifications until matching id (bounded).
        for _ in 0..50 {
            let msg = self.recv()?;
            if msg.contains(&format!("\"id\":{}", id)) {
                return Ok(msg);
            }
        }
        Err("lsp: no response".into())
    }
    pub fn initialize(&mut self, root: &Path) -> Result<String, String> {
        self.request(
            "initialize",
            &format!(
                "{{\"processId\":null,\"rootUri\":\"file://{}\",\"capabilities\":{{}}}}",
                root.display()
            ),
        )
    }
}
impl Drop for LspClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}
pub fn lsp_available() -> bool {
    Command::new("rust-analyzer")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

// ---------- Streaming chunked editing ----------
/// Replace byte range [start,end) streaming through a temp file in 64 KiB
/// chunks, atomic rename. Whole file never resident.
pub fn streaming_replace(
    path: &Path,
    start: u64,
    end: u64,
    replacement: &[u8],
) -> std::io::Result<()> {
    let tmp = path.with_extension("keimtmp");
    {
        let mut src = std::fs::File::open(path)?;
        let mut dst = std::fs::File::create(&tmp)?;
        let mut remaining = start;
        let mut buf = [0u8; 65536];
        while remaining > 0 {
            let n = src.read(&mut buf[..(remaining.min(65536) as usize)])?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])?;
            remaining -= n as u64;
        }
        dst.write_all(replacement)?;
        use std::io::Seek;
        src.seek(std::io::SeekFrom::Start(end))?;
        loop {
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])?;
        }
        dst.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}
pub fn read_chunk(path: &Path, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Seek;
    let mut f = std::fs::File::open(path)?;
    f.seek(std::io::SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

// ---------- Build cache awareness ----------
#[derive(Clone, Debug, Default)]
pub struct BuildCache {
    pub target_bytes: u64,
    pub incremental: bool,
    pub sccache: bool,
    pub advice: String,
}
fn dir_bytes(p: &Path, depth: usize) -> u64 {
    if depth == 0 {
        return 0;
    }
    std::fs::read_dir(p)
        .map(|rd| {
            rd.flatten()
                .map(|e| {
                    let path = e.path();
                    if path.is_dir() {
                        dir_bytes(&path, depth - 1)
                    } else {
                        e.metadata().map(|m| m.len()).unwrap_or(0)
                    }
                })
                .sum()
        })
        .unwrap_or(0)
}
pub fn build_cache(root: &Path) -> BuildCache {
    let target = root.join("target");
    let target_bytes = if target.exists() {
        dir_bytes(&target, 3)
    } else {
        0
    };
    let incremental = std::env::var("CARGO_INCREMENTAL")
        .map(|v| v != "0")
        .unwrap_or(true);
    let sccache = Command::new("sccache")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let advice = if target_bytes == 0 {
        "no target/ yet: first build populates cache; keep CARGO_INCREMENTAL=1".into()
    } else if !incremental {
        "enable CARGO_INCREMENTAL=1 for edit-test loops".into()
    } else {
        format!(
            "reuse target/ ({:.1} MB sampled); affected-test \
        selection avoids full rebuilds",
            target_bytes as f64 / 1e6
        )
    };
    BuildCache {
        target_bytes,
        incremental,
        sccache,
        advice,
    }
}

// ---------- Cascade resolver for coding tasks ----------
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CodeTier {
    Index,
    LocalCompletion,
    DiffContext,
    Expert,
}
impl CodeTier {
    pub fn name(self) -> &'static str {
        match self {
            CodeTier::Index => "repo-index",
            CodeTier::LocalCompletion => "local-completion",
            CodeTier::DiffContext => "diff-context",
            CodeTier::Expert => "orion-synthexis",
        }
    }
}
#[derive(Clone, Debug)]
pub struct CodeAnswer {
    pub text: String,
    pub tier: CodeTier,
    pub confidence: f32,
    pub latency_us: u128,
    pub context_bytes: usize,
}
pub struct LowRamCoder {
    pub index: RepoIndex,
    pub completion: Option<LocalCompletion>,
    pub resolved: [usize; 4],
    pub total: usize,
}
impl LowRamCoder {
    pub fn new(root: &Path) -> std::io::Result<Self> {
        let index = RepoIndex::build(root, 2_000_000)?;
        Ok(LowRamCoder {
            index,
            completion: None,
            resolved: [0; 4],
            total: 0,
        })
    }
    pub fn ensure_completion(&mut self, max_tokens: usize) {
        if self.completion.is_none() {
            self.completion = Some(LocalCompletion::build(&self.index, max_tokens));
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.index.resident_bytes()
            + self
                .completion
                .as_ref()
                .map(|c| c.resident_bytes())
                .unwrap_or(0)
    }
    /// Resolve without experts where possible; Expert tier = escalation
    /// marker carrying diff-only context for Orion-Synthexis.
    pub fn answer(&mut self, task: &str) -> CodeAnswer {
        let t0 = Instant::now();
        self.total += 1;
        let lower = task.to_lowercase();
        // Symbol definition lookup.
        for prefix in ["where is ", "define ", "definition of "] {
            if let Some(sym) = lower.strip_prefix(prefix) {
                let sym = sym.trim().trim_end_matches('?');
                // Recover original case from index keys.
                if let Some(key) = self
                    .index
                    .symbol_def
                    .keys()
                    .find(|k| k.to_lowercase() == sym)
                {
                    let files = self.index.definition(key);
                    self.resolved[0] += 1;
                    let detail: Vec<String> = self
                        .index
                        .definitions(key)
                        .iter()
                        .map(|(p, d)| {
                            format!(
                                "{} {} {}:{} {}",
                                d.kind,
                                d.qualified(),
                                p,
                                d.line,
                                d.signature
                            )
                        })
                        .collect();
                    return CodeAnswer {
                        text: if detail.is_empty() {
                            format!("{} defined in {:?}", key, files)
                        } else {
                            detail.join("\n")
                        },
                        tier: CodeTier::Index,
                        confidence: 1.0,
                        latency_us: t0.elapsed().as_micros(),
                        context_bytes: 0,
                    };
                }
            }
        }
        // Text search.
        if let Some(q) = lower.strip_prefix("search ") {
            let hits = self.index.search(q.trim(), 10);
            if !hits.is_empty() {
                self.resolved[0] += 1;
                return CodeAnswer {
                    text: format!("{:?}", hits),
                    tier: CodeTier::Index,
                    confidence: 0.95,
                    latency_us: t0.elapsed().as_micros(),
                    context_bytes: 0,
                };
            }
        }
        // Completion.
        if let Some(prefix) = task.strip_prefix("complete:") {
            self.ensure_completion(120_000);
            if let Some((text, conf)) = self
                .completion
                .as_ref()
                .and_then(|c| c.complete(prefix.trim(), 12))
            {
                if conf >= 0.2 {
                    self.resolved[1] += 1;
                    return CodeAnswer {
                        text,
                        tier: CodeTier::LocalCompletion,
                        confidence: conf,
                        latency_us: t0.elapsed().as_micros(),
                        context_bytes: 0,
                    };
                }
            }
        }
        // Diff tasks: assemble diff-only context, escalate with small context.
        if task.contains("diff --git") || task.contains("+++ b/") {
            let dc = diff_context(&self.index, task, 8192);
            self.resolved[2] += 1;
            return CodeAnswer {
                text: dc.context,
                tier: CodeTier::DiffContext,
                confidence: 0.5,
                latency_us: t0.elapsed().as_micros(),
                context_bytes: dc.bytes,
            };
        }
        self.resolved[3] += 1;
        CodeAnswer {
            text: format!("escalate to Orion-Synthexis: {task}"),
            tier: CodeTier::Expert,
            confidence: 0.0,
            latency_us: t0.elapsed().as_micros(),
            context_bytes: task.len(),
        }
    }
    pub fn resolved_without_experts_pct(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.total - self.resolved[3]) as f64 / self.total as f64 * 100.0
        }
    }
}

// ---------- GUI coding panel (egui; one-line lib.rs wiring) ----------
pub fn coding_panel(
    ui: &mut eframe::egui::Ui,
    coder: &mut LowRamCoder,
    task: &mut String,
    last: &mut Option<CodeAnswer>,
) {
    ui.heading("Low-RAM coding (before Orion-Synthexis)");
    ui.label(format!(
        "index: {} files, {:.1} MB source, resident {:.2} MB, \
        RSS {:.1} MB",
        coder.index.files.len(),
        coder.index.total_source_bytes as f64 / 1e6,
        coder.resident_bytes() as f64 / 1e6,
        rss_bytes() as f64 / 1e6
    ));
    ui.label(format!(
        "resolved without experts: {:.0}% ({}/{})",
        coder.resolved_without_experts_pct(),
        coder.total - coder.resolved[3],
        coder.total
    ));
    ui.text_edit_singleline(task);
    if ui.button("Answer (cascade)").clicked() {
        *last = Some(coder.answer(&task.clone()));
    }
    if let Some(a) = last {
        ui.label(format!(
            "[{}] conf {:.2} {} us ctx {} B",
            a.tier.name(),
            a.confidence,
            a.latency_us,
            a.context_bytes
        ));
        ui.label(&a.text);
    }
    let bc = build_cache(&coder.index.root);
    ui.label(format!("build cache: {}", bc.advice));
    ui.label(format!(
        "LSP rust-analyzer: {}",
        if lsp_available() {
            "available"
        } else {
            "not found (index fallback)"
        }
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("keim-lowram-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("tests")).unwrap();
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn parse_header(x: &str) -> usize { x.len() }\n\
             pub struct Widget { pub n: usize }\n\
             pub fn use_it() -> usize { parse_header(\"abc\") }\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("tests/parse_test.rs"),
            "use x::parse_header;\n#[test] fn t() { assert_eq!(parse_header(\"a\"),1); }\n",
        )
        .unwrap();
        dir
    }
    #[test]
    fn index_search_symbol_roundtrip() {
        let dir = fixture("index");
        let idx = RepoIndex::build(&dir, 1_000_000).unwrap();
        assert_eq!(idx.files.len(), 2);
        assert!(idx
            .definition("parse_header")
            .iter()
            .any(|f| f.contains("lib.rs")));
        assert!(!idx.search("parse_header", 5).is_empty());
        let saved = dir.join("index.txt");
        idx.save(&saved).unwrap();
        let loaded = RepoIndex::load(&dir, &saved).unwrap();
        assert_eq!(loaded.files.len(), 2);
        assert!(!loaded.search("Widget", 5).is_empty());
        assert!(loaded
            .definitions("parse_header")
            .iter()
            .any(|(_, d)| d.kind == "fn" && d.line >= 1));
        assert!(idx.resident_bytes() > 0);
    }
    #[test]
    fn diff_context_and_tests() {
        let dir = fixture("diff");
        let idx = RepoIndex::build(&dir, 1_000_000).unwrap();
        let diff = "diff --git a/src/lib.rs b/src/lib.rs\n\
            +++ b/src/lib.rs\n+pub fn parse_header2() {}\n";
        let dc = diff_context(&idx, diff, 4096);
        assert_eq!(dc.changed_files, vec!["src/lib.rs".to_string()]);
        assert!(dc.bytes <= 4096);
        let sel = affected_tests(&idx, &dc.changed_files);
        assert!(sel.command.contains("cargo test"));
    }
    #[test]
    fn completion_and_cascade() {
        let dir = fixture("cascade");
        let mut coder = LowRamCoder::new(&dir).unwrap();
        let a = coder.answer("where is parse_header");
        assert_eq!(a.tier, CodeTier::Index);
        let b = coder.answer("complete: pub fn parse_header");
        assert!(b.tier == CodeTier::LocalCompletion || b.tier == CodeTier::Expert);
        let c = coder.answer("write a distributed consensus protocol");
        assert_eq!(c.tier, CodeTier::Expert);
        assert!(coder.resolved_without_experts_pct() > 0.0);
    }
    #[test]
    fn streaming_edit_and_patch_verify() {
        let dir = fixture("stream");
        let f = dir.join("src/lib.rs");
        let before = std::fs::read_to_string(&f).unwrap();
        streaming_replace(&f, 0, 3, b"pub").unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), before);
        let chunk = read_chunk(&f, 0, 3).unwrap();
        assert_eq!(&chunk, b"pub");
        // git apply --check needs a repo; non-repo must fail gracefully.
        let v = verify_patch(&dir, "not a patch");
        assert!(!v.applies);
    }
    #[test]
    fn real_parser_rust_impl_trait_nested() {
        // Heuristic misses impl/trait methods and invents comment symbols.
        let src = "// fn fake_comment() {}\n            pub struct Widget;\n            impl Widget { pub fn spin(&self) -> usize { 1 } }\n            pub trait Draw { fn draw(&self); }\n            mod inner { pub fn nested_fn() {} }\n            const MAX: usize = 3;\n";
        let (defs, parser) = extract_symbol_defs(src, "rust", "rs");
        assert_eq!(parser, "syn");
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(
            names.contains(&"spin")
                && names.contains(&"draw")
                && names.contains(&"nested_fn")
                && names.contains(&"MAX")
        );
        assert!(!names.contains(&"fake_comment"));
        let spin = defs.iter().find(|d| d.name == "spin").unwrap();
        assert_eq!(spin.kind, "method");
        assert_eq!(spin.container.as_deref(), Some("Widget"));
        assert!(spin.signature.contains("spin") && spin.line >= 3);
        let heur = extract_symbols_heuristic(src, "rust");
        assert!(heur.contains(&"fake_comment".to_string()) || !heur.contains(&"spin".to_string()));
    }
    #[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
    #[test]
    fn real_parser_other_languages() {
        let cases: &[(&str, &str, &str, &[&str])] = &[
            ("python", "py",
             "class Greeter:\n    def hello(self):\n        pass\n              @decorator\ndef top_level():\n    pass\n",
             &["Greeter", "hello", "top_level"]),
            ("typescript", "ts",
             "export interface Shape { area(): number }\n              export class Circle implements Shape { area() { return 1; } }\n              export const make = () => new Circle();\n              type Id = string;\n",
             &["Shape", "Circle", "area", "make", "Id"]),
            ("javascript", "js",
             "function run() {}\nclass Box { open() {} }\n              const helper = () => 1;\n",
             &["run", "Box", "open", "helper"]),
            ("go", "go",
             "package main\ntype Server struct{}\n              func (s *Server) Start() {}\nfunc main() {}\nconst Port = 80\n",
             &["Server", "Start", "main", "Port"]),
            ("c", "c",
             "struct Point { int x; };\nint add(int a, int b) { return a+b; }\n              int proto(int x);\n",
             &["Point", "add", "proto"]),
            ("cpp", "cpp",
             "class Engine { public: void start(); };\n              void Engine::start() {}\nstruct Config {};\n",
             &["Engine", "start", "Config"]),
            ("java", "java",
             "public class Main { public static void main(String[] a) {} }\n              interface Runner { void run(); }\n",
             &["Main", "main", "Runner", "run"]),
        ];
        for (lang, ext, src, want) in cases {
            let (defs, parser) = extract_symbol_defs(src, lang, ext);
            assert_eq!(parser, "tree-sitter", "{lang}");
            let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
            for w in *want {
                assert!(names.contains(w), "{lang} missing {w}: {names:?}");
            }
            assert!(
                defs.iter().all(|d| d.line >= 1 && !d.signature.is_empty()),
                "{lang} spans/signatures"
            );
        }
        // Unsupported language falls back gracefully.
        let (_, parser) = extract_symbol_defs("fn x() {}", "text", "txt");
        assert_eq!(parser, "heuristic");
    }

    #[test]
    fn ast_and_cache() {
        let s = ast_summary("fn a() { if true { } }", "rust");
        assert!(s.balanced && s.symbols.contains(&"a".to_string()));
        let bc = build_cache(Path::new("/nonexistent"));
        assert_eq!(bc.target_bytes, 0);
        let _ = SystemTime::now();
    }
}
