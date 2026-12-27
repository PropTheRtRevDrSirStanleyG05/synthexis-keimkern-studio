//! Code verification (Stanley, Phase 2, 2026-12-26): ALL practical
//! code-verification mechanisms as the verification stage of the
//! ONE Pseudo-AI executive — perception/calculator, structured
//! candidate generators, Chimera/reasoning, voting, citation and
//! this stage are one architecture, not separate modules or
//! optional sidecars, and not a callable tool.
//! `CentralExecutive::finalize_answer` runs this stage on code
//! blocks (fenced or unfenced code-like) in every draft (bounded
//! budget) and selects a re-verified repair on failure; the direct
//! API here runs full budgets.
//!
//! 12 mechanisms + dependency/license audit, across 18 language
//! adapters. Execution honesty (fail-closed labeling):
//! - Python and JavaScript are EXECUTED with a separate-process
//!   harness: candidate code runs in a worker process that receives
//!   only the code and call requests, while the trusted evaluator
//!   process holds the spec/expected values and the per-job nonce
//!   (OS randomness, stdin pipe only — never in a file, env, or
//!   cmdline the candidate can read, so the old in-file nonce
//!   sentinel forgery is closed). Candidate stdout is drained as
//!   untrusted noise and never parsed for a verdict. Setsid
//!   grandchildren are bounded by subreaper marking + supervisor
//!   descendant sweep, timeout/group kill, bounded joins, and
//!   output caps with a hard flood kill (see tool_sandbox).
//!   This is process isolation, NOT a kernel sandbox: candidate code
//!   runs as the same user. TypeScript executes only when type
//!   stripping is trivially safe; otherwise it is static-only.
//! - Every other language (incl. shell/SQL/WAT) is static + contract
//!   + symbolic only. No execution is ever claimed for them; each
//!   mechanism result's evidence is prefixed `execution-verified:` or
//!   `static-only:` accordingly.
//! - Report label is `verified-by-execution` only when spec-example
//!   tests / property / differential / contract checks actually ran
//!   and passed; `static-checked` when only static checks (plus at
//!   most a characterization smoke run) passed; `UNVERIFIED` on any
//!   failure or skip of a required check (static, type, taint, and
//!   unit tests when a spec was supplied).
//!
//! Spec DSL (the `spec` argument, line-based, trusted caller input —
//! expressions are embedded in the harness for executable languages):
//! ```text
//! add(2, 3) == 5                  example (also `add(2, 3) -> 5`)
//! property: add(x, y) == add(y, x)  over generated x, y (shrunk on failure)
//! pre: x > 0                      contract precondition (param names)
//! post: result > x                contract postcondition (`result` bound)
//! invariant: result >= 0          checked after every contract call
//! symbolic: result == x * x       bounded-domain check over params+result
//! complexity: O(n)                declared bound checked vs measured scaling
//! ```
//! Contracts may also be declared in code comments:
//! `// pre: ...`, `# post: ...`, `-- invariant: ...` etc.
//!
//! Low-RAM caps: code size cap, findings cap, bounded fuzz/property/
//! mutation budgets, per-run timeouts. Deterministic seeded RNG;
//! proof hash excludes latencies so replay is bit-stable.

use crate::tool_sandbox::{random_nonce_hex, HarnessProcess, HarnessRecv};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ types
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Language {
    JavaScript,
    TypeScript,
    Python,
    Rust,
    C,
    Cpp,
    Java,
    Kotlin,
    CSharp,
    Go,
    Php,
    Ruby,
    Swift,
    Lua,
    Sql,
    HtmlCss,
    Shell,
    Wat,
}
impl Language {
    pub const ALL: [Language; 18] = [
        Language::JavaScript, Language::TypeScript, Language::Python,
        Language::Rust, Language::C, Language::Cpp, Language::Java,
        Language::Kotlin, Language::CSharp, Language::Go, Language::Php,
        Language::Ruby, Language::Swift, Language::Lua, Language::Sql,
        Language::HtmlCss, Language::Shell, Language::Wat,
    ];
    pub fn name(&self) -> &'static str {
        match self {
            Language::JavaScript => "javascript",
            Language::TypeScript => "typescript",
            Language::Python => "python",
            Language::Rust => "rust",
            Language::C => "c",
            Language::Cpp => "cpp",
            Language::Java => "java",
            Language::Kotlin => "kotlin",
            Language::CSharp => "csharp",
            Language::Go => "go",
            Language::Php => "php",
            Language::Ruby => "ruby",
            Language::Swift => "swift",
            Language::Lua => "lua",
            Language::Sql => "sql",
            Language::HtmlCss => "html/css",
            Language::Shell => "shell",
            Language::Wat => "wat",
        }
    }
    pub fn from_hint(hint: &str) -> Option<Language> {
        let h = hint.trim().trim_start_matches('.').to_ascii_lowercase();
        Some(match h.as_str() {
            "javascript" | "js" | "node" | "mjs" | "cjs" => Language::JavaScript,
            "typescript" | "ts" | "tsx" => Language::TypeScript,
            "python" | "py" | "python3" => Language::Python,
            "rust" | "rs" => Language::Rust,
            "c" | "h" => Language::C,
            "cpp" | "c++" | "cxx" | "cc" | "hpp" => Language::Cpp,
            "java" => Language::Java,
            "kotlin" | "kt" | "kts" => Language::Kotlin,
            "csharp" | "c#" | "cs" => Language::CSharp,
            "go" | "golang" => Language::Go,
            "php" => Language::Php,
            "ruby" | "rb" => Language::Ruby,
            "swift" => Language::Swift,
            "lua" => Language::Lua,
            "sql" => Language::Sql,
            "html" | "css" | "html/css" | "htm" => Language::HtmlCss,
            "shell" | "bash" | "sh" | "zsh" => Language::Shell,
            "wat" | "wasm" | "webassembly" => Language::Wat,
            _ => return None,
        })
    }
    /// Languages executed in a subprocess. TypeScript is conditional
    /// (trivially-safe type stripping only) and handled separately.
    pub fn executable(&self) -> bool {
        matches!(self, Language::Python | Language::JavaScript)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mechanism {
    StaticAnalysis,
    TypeShape,
    UnitTests,
    PropertyTests,
    Fuzzing,
    Differential,
    Mutation,
    Contract,
    Symbolic,
    TaintSecurity,
    Complexity,
    CoverageReplay,
    LicenseAudit,
}
impl Mechanism {
    pub const ALL: [Mechanism; 13] = [
        Mechanism::StaticAnalysis, Mechanism::TypeShape, Mechanism::UnitTests,
        Mechanism::PropertyTests, Mechanism::Fuzzing, Mechanism::Differential,
        Mechanism::Mutation, Mechanism::Contract, Mechanism::Symbolic,
        Mechanism::TaintSecurity, Mechanism::Complexity,
        Mechanism::CoverageReplay, Mechanism::LicenseAudit,
    ];
    pub fn name(&self) -> &'static str {
        match self {
            Mechanism::StaticAnalysis => "static",
            Mechanism::TypeShape => "type",
            Mechanism::UnitTests => "unit",
            Mechanism::PropertyTests => "property",
            Mechanism::Fuzzing => "fuzz",
            Mechanism::Differential => "differential",
            Mechanism::Mutation => "mutation",
            Mechanism::Contract => "contract",
            Mechanism::Symbolic => "symbolic",
            Mechanism::TaintSecurity => "taint",
            Mechanism::Complexity => "complexity",
            Mechanism::CoverageReplay => "coverage-replay",
            Mechanism::LicenseAudit => "license",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Status {
    Pass,
    Fail,
    Skipped(String),
}
impl Status {
    pub fn name(&self) -> &'static str {
        match self {
            Status::Pass => "pass",
            Status::Fail => "FAIL",
            Status::Skipped(_) => "skipped",
        }
    }
    pub fn is_pass(&self) -> bool { matches!(self, Status::Pass) }
    pub fn is_fail(&self) -> bool { matches!(self, Status::Fail) }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechanismResult {
    pub mechanism: Mechanism,
    pub status: Status,
    pub findings: Vec<String>,
    pub evidence: String,
    pub latency_ms: u64,
    /// Mechanism score where meaningful: mutation kill rate,
    /// coverage fraction, complexity exponent.
    pub score: Option<f64>,
}
impl MechanismResult {
    fn new(mechanism: Mechanism, status: Status, findings: Vec<String>,
           evidence: String, started: Instant) -> Self {
        MechanismResult {
            mechanism, status, findings, evidence,
            latency_ms: started.elapsed().as_millis() as u64, score: None,
        }
    }
    fn skipped(mechanism: Mechanism, reason: impl Into<String>) -> Self {
        MechanismResult {
            mechanism, status: Status::Skipped(reason.into()),
            findings: Vec::new(), evidence: String::new(),
            latency_ms: 0, score: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VerifyConfig {
    /// Enabled mechanisms; empty = all.
    pub mechanisms: Vec<Mechanism>,
    pub max_fuzz_cases: usize,
    pub property_cases: usize,
    pub mutation_limit: usize,
    /// Per-subprocess timeout.
    pub timeout_ms: u64,
    pub seed: u64,
    pub max_code_bytes: usize,
    pub max_findings: usize,
}
impl Default for VerifyConfig {
    fn default() -> Self {
        VerifyConfig {
            mechanisms: Vec::new(),
            max_fuzz_cases: 128,
            property_cases: 64,
            mutation_limit: 12,
            timeout_ms: 2_000,
            seed: 0x5eed_c0de,
            max_code_bytes: 64 * 1024,
            max_findings: 32,
        }
    }
}
impl VerifyConfig {
    /// Bounded budget for the finalize_answer bottleneck path.
    pub fn bounded() -> Self {
        VerifyConfig {
            mechanisms: vec![
                Mechanism::StaticAnalysis, Mechanism::TypeShape,
                Mechanism::UnitTests, Mechanism::TaintSecurity,
                Mechanism::Symbolic, Mechanism::Complexity,
                Mechanism::LicenseAudit,
            ],
            max_fuzz_cases: 0,
            property_cases: 0,
            mutation_limit: 0,
            timeout_ms: 600,
            ..VerifyConfig::default()
        }
    }
    pub fn enabled(&self, m: Mechanism) -> bool {
        self.mechanisms.is_empty() || self.mechanisms.contains(&m)
    }
    fn cap(&self, mut findings: Vec<String>) -> Vec<String> {
        if findings.len() > self.max_findings {
            let extra = findings.len() - self.max_findings;
            findings.truncate(self.max_findings);
            findings.push(format!("…and {extra} more findings (capped)"));
        }
        findings
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeVerificationReport {
    pub language: Language,
    /// True only when tests actually executed and passed (spec
    /// examples / property / differential / contract), never for a
    /// characterization smoke run alone.
    pub execution_verified: bool,
    /// "verified-by-execution" | "static-checked" | "UNVERIFIED …"
    pub label: String,
    pub results: Vec<MechanismResult>,
    pub proof_hash: String,
    pub resident_bytes: usize,
    pub code_bytes: usize,
}
impl CodeVerificationReport {
    pub fn result(&self, m: Mechanism) -> Option<&MechanismResult> {
        self.results.iter().find(|r| r.mechanism == m)
    }
    pub fn passed(&self) -> bool { !self.label.starts_with("UNVERIFIED") }
    pub fn summary(&self) -> String {
        let parts: Vec<String> = self.results.iter()
            .filter(|r| !matches!(r.status, Status::Skipped(_)))
            .map(|r| format!("{}={}", r.mechanism.name(), r.status.name()))
            .collect();
        format!("{}:{} [{}] proof={}", self.language.name(), self.label,
                parts.join(" "), &self.proof_hash[..self.proof_hash.len().min(8)])
    }
    pub fn status_line(&self) -> String { format!("code-verify[{}]", self.summary()) }
}

// ------------------------------------------------------------------ utils
/// Deterministic seeded RNG (xorshift64*).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.max(1)) }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 { if n == 0 { 0 } else { self.next_u64() % n } }
    pub fn int_range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
}

fn fnv_hex(parts: &[&[u8]]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    for part in parts {
        for b in (part.len() as u64).to_le_bytes().iter().chain(part.iter()) {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

fn contains_word(hay: &str, word: &str) -> bool {
    let bytes = hay.as_bytes();
    let w = word.as_bytes();
    if w.is_empty() || bytes.len() < w.len() { return false; }
    (0..=bytes.len() - w.len()).any(|i| {
        &bytes[i..i + w.len()] == w
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && (i + w.len() == bytes.len()
                || !(bytes[i + w.len()].is_ascii_alphanumeric() || bytes[i + w.len()] == b'_'))
    })
}

/// Line (1-based) of the first occurrence of `needle`.
fn line_of(code: &str, needle: &str) -> Option<usize> {
    code.find(needle).map(|pos| code[..pos].matches('\n').count() + 1)
}

/// Strip string literals and comments (per language family) so
/// structural checks don't fire inside them. Keeps newlines.
fn strip_strings_comments(code: &str, lang: Language) -> String {
    let hash_comments = matches!(lang, Language::Python | Language::Ruby
        | Language::Shell | Language::Php);
    let dash_comments = matches!(lang, Language::Lua | Language::Sql);
    let semi_comments = matches!(lang, Language::Wat);
    let mut out = String::with_capacity(code.len());
    let chars: Vec<char> = code.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied().unwrap_or('\0');
        if c == '/' && next == '*' {
            while i < chars.len() && !(chars[i] == '*' && chars.get(i + 1) == Some(&'/')) {
                if chars[i] == '\n' { out.push('\n'); }
                i += 1;
            }
            i = (i + 2).min(chars.len());
        } else if (c == '/' && next == '/'
            // Python/Ruby/Shell use // as an operator, Lua/SQL use --,
            // WAT uses ;;, CSS has no line comments.
            && !matches!(lang, Language::Python | Language::Ruby
                | Language::Shell | Language::Lua | Language::Sql
                | Language::Wat | Language::HtmlCss))
            || (hash_comments && c == '#')
            || (dash_comments && c == '-' && next == '-')
            || (semi_comments && c == ';' && next == ';')
        {
            while i < chars.len() && chars[i] != '\n' { i += 1; }
        } else if c == '"' || c == '\'' || c == '`' {
            let quote = c;
            out.push(quote);
            i += 1;
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' { i += 1; }
                if i < chars.len() && chars[i] == '\n' { out.push('\n'); }
                i += 1;
            }
            if i < chars.len() { out.push(quote); i += 1; }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Fenced code blocks in a draft: (language hint, code).
pub fn extract_code_blocks(text: &str) -> Vec<(Option<String>, String)> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after = &rest[start + 3..];
        let (hint, body_start) = match after.find('\n') {
            Some(nl) => {
                let h = after[..nl].trim();
                (if h.is_empty() { None } else { Some(h.to_string()) }, nl + 1)
            }
            None => break,
        };
        let body = &after[body_start..];
        match body.find("```") {
            Some(end) => {
                blocks.push((hint, body[..end].to_string()));
                rest = &body[end + 3..];
            }
            None => {
                blocks.push((hint, body.to_string()));
                break;
            }
        }
    }
    blocks
}

/// A code block located in a draft, with the byte span of its body
/// inside the draft text so a verified repair can replace exactly
/// that span (fence/prose around it untouched).
#[derive(Clone, Debug, PartialEq)]
pub struct DraftCodeBlock {
    pub hint: Option<String>,
    pub code: String,
    pub start: usize,
    pub end: usize,
    /// True when the block was fenced; false for an unfenced
    /// code-like draft/region (code-only answers are usually
    /// unfenced, and previously escaped verification entirely).
    pub fenced: bool,
}

/// True when a single line is shaped like code rather than prose.
/// Conservative: declaration keywords, block punctuation, indented
/// bodies, calls/assignments with operators. Ordinary sentences
/// (capitalised words, terminal period, no operators) are not code.
fn code_like_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    const STARTERS: &[&str] = &[
        "def ", "class ", "import ", "from ", "return ", "return;", "if ", "elif ",
        "else:", "else {", "for ", "while ", "try:", "except", "with ", "fn ",
        "func ", "function ", "pub fn ", "impl ", "struct ", "enum ", "let ",
        "let mut ", "const ", "var ", "public ", "private ", "static ", "package ",
        "using ", "#include", "#!/", "select ", "insert into", "update ",
        "delete from", "create table", "local ", "end", "}", "});", "print(",
        "println!", "console.log", "echo ", "set -e",
    ];
    let lower = t.to_ascii_lowercase();
    if STARTERS.iter().any(|s| lower.starts_with(s)) {
        return true;
    }
    if line.starts_with("    ") || line.starts_with('\t') {
        // Indented body line with any code punctuation.
        return t.chars().any(|c| "()[]{}=<>+-*/%".contains(c));
    }
    // Assignment / call / block punctuation shapes.
    let has_op = t.contains(" = ") || t.contains("==") || t.contains("=>")
        || t.contains(":=") || t.contains("+=") || t.contains("-=");
    let call_shape = t.contains('(') && t.contains(')')
        && !t.contains(". ")
        && t.split_whitespace().count() <= 12;
    (has_op && !t.ends_with('.'))
        || (call_shape && (t.ends_with(';') || t.ends_with('{') || t.ends_with('}')
            || t.ends_with(':') || t.ends_with(')')))
        || t.ends_with('{') || t.ends_with("};")
}

/// True when a text region is predominantly code. Requires a
/// declaration starter or a clear majority of code-like lines, so
/// prose that merely mentions code is not treated as a code block.
pub fn is_code_like(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return false;
    }
    let code_lines = lines.iter().filter(|l| code_like_line(l)).count();
    // A prose first line means this region is not itself code
    // (draft_code_blocks extracts the code region after an intro).
    let first_raw = lines[0].trim();
    if !code_like_line(first_raw)
        && !first_raw.starts_with('#')
        && !first_raw.starts_with("//")
        && first_raw.split_whitespace().count() >= 3
    {
        return false;
    }
    let first = lines[0].trim().to_ascii_lowercase();
    let decl_start = [
        "def ", "class ", "import ", "from ", "fn ", "func ", "function ",
        "pub fn ", "impl ", "#include", "package ", "public ", "#!/",
        "select ", "const ", "let ", "var ",
    ]
    .iter()
    .any(|s| first.starts_with(s));
    if decl_start && code_lines * 2 >= lines.len() {
        return true;
    }
    lines.len() >= 2 && code_lines * 3 >= lines.len() * 2 && code_lines >= 2
}

/// Code blocks in a draft for verification: fenced blocks when
/// present; otherwise an unfenced code-like draft (whole text, or
/// the region from the first declaration line to the end when a
/// short prose intro precedes it) as a single block.
pub fn draft_code_blocks(text: &str) -> Vec<DraftCodeBlock> {
    let mut blocks = Vec::new();
    let mut rest_start = 0usize;
    loop {
        let rest = &text[rest_start..];
        let Some(start) = rest.find("```") else { break };
        let after = &rest[start + 3..];
        let Some(nl) = after.find('\n') else { break };
        let hint_raw = after[..nl].trim();
        let hint = if hint_raw.is_empty() { None } else { Some(hint_raw.to_string()) };
        let body_start = rest_start + start + 3 + nl + 1;
        let body = &text[body_start..];
        match body.find("```") {
            Some(end) => {
                blocks.push(DraftCodeBlock {
                    hint,
                    code: body[..end].to_string(),
                    start: body_start,
                    end: body_start + end,
                    fenced: true,
                });
                rest_start = body_start + end + 3;
            }
            None => {
                blocks.push(DraftCodeBlock {
                    hint,
                    code: body.to_string(),
                    start: body_start,
                    end: text.len(),
                    fenced: true,
                });
                break;
            }
        }
    }
    if !blocks.is_empty() {
        return blocks;
    }
    // Unfenced: whole draft code-like?
    let trimmed_start = text.len() - text.trim_start().len();
    let trimmed = text.trim();
    if is_code_like(trimmed) {
        return vec![DraftCodeBlock {
            hint: None,
            code: trimmed.to_string(),
            start: trimmed_start,
            end: trimmed_start + trimmed.len(),
            fenced: false,
        }];
    }
    // Short prose intro followed by a declaration-led code region.
    let mut offset = 0usize;
    for line in text.lines() {
        let t = line.trim().to_ascii_lowercase();
        let decl = ["def ", "class ", "fn ", "func ", "function ", "pub fn "]
            .iter()
            .any(|s| t.starts_with(s));
        if decl {
            let raw_region = &text[offset..];
            let lead = raw_region.len() - raw_region.trim_start().len();
            let region = raw_region.trim();
            if is_code_like(region) {
                return vec![DraftCodeBlock {
                    hint: None,
                    code: region.to_string(),
                    start: offset + lead,
                    end: offset + lead + region.len(),
                    fenced: false,
                }];
            }
            break;
        }
        offset += line.len() + 1;
        if offset > text.len() {
            break;
        }
    }
    Vec::new()
}

/// Verification spec extracted from a query's own assert examples
/// (`assert f(2) == 4` lines, incl. after "It must pass:"). These
/// are the caller's stated tests, so executing the draft against
/// them in finalize is verification, not benchmark fitting.
/// Returns None when the query states no assert examples.
pub fn spec_from_query(query: &str) -> Option<String> {
    let mut specs: Vec<String> = Vec::new();
    for line in query.lines() {
        let mut t = line.trim();
        if let Some(pos) = t.find("assert ") {
            t = &t[pos + "assert ".len()..];
        } else {
            continue;
        }
        let t = t.trim().trim_end_matches(';');
        // Only equality examples map onto the spec DSL.
        if t.contains("==") && t.contains('(') && t.len() <= 512 {
            specs.push(t.to_string());
        }
        if specs.len() >= 8 {
            break;
        }
    }
    if specs.is_empty() { None } else { Some(specs.join("\n")) }
}

/// Bounded deterministic repair candidates for a failing code
/// block: (repair name, repaired code). Each candidate fixes one
/// well-defined static defect class; the caller re-verifies every
/// candidate and selects only one that passes — a repair is never
/// served on the strength of the transformation alone. At most 4
/// candidates, deduplicated, never equal to the input.
pub fn repair_candidates(code: &str, lang: Language) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut push = |name: &str, cand: String| {
        if cand != code && !out.iter().any(|(_, c)| *c == cand) && out.len() < 4 {
            out.push((name.to_string(), cand));
        }
    };
    match lang {
        Language::Python => {
            // Mutable default argument -> None sentinel + guard.
            for line in code.lines() {
                let t = line.trim_start();
                if !t.starts_with("def ") {
                    continue;
                }
                for (pat, empty) in [("=[]", "[]"), ("= []", "[]"), ("={}", "{}"), ("= {}", "{}")] {
                    if let Some(pos) = line.find(pat) {
                        let before = &line[..pos];
                        let param: String = before
                            .rsplit(|c: char| c == '(' || c == ',' || c.is_whitespace())
                            .next()
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        if param.is_empty()
                            || !param.chars().all(|c| c.is_alphanumeric() || c == '_')
                        {
                            continue;
                        }
                        let indent_len = line.len() - t.len();
                        let indent = &line[..indent_len];
                        let fixed_line = format!(
                            "{}={}{}",
                            before,
                            "None",
                            &line[pos + pat.len()..]
                        );
                        let mut repaired = code.replacen(line, &fixed_line, 1);
                        // Insert the guard as the first body line
                        // (after the fixed def line itself).
                        if let Some(def_end) = repaired.find(&fixed_line)
                            .map(|pos| pos + fixed_line.len())
                        {
                            let guard = format!(
                                "\n{indent}    if {param} is None:\n{indent}        {param} = {empty}"
                            );
                            repaired.insert_str(def_end, &guard);
                        }
                        push("mutable-default-to-none", repaired);
                        break;
                    }
                }
            }
            // Bare except -> except Exception.
            if code.lines().any(|l| matches!(l.trim(), "except:" | "except :")) {
                let repaired = code
                    .lines()
                    .map(|l| {
                        if matches!(l.trim(), "except:" | "except :") {
                            format!("{}except Exception:", &l[..l.len() - l.trim_start().len()])
                        } else {
                            l.to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                push("bare-except-to-exception", repaired);
            }
            // Missing colon on a block header followed by an
            // indented body.
            let lines: Vec<&str> = code.lines().collect();
            let mut fixed: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
            let mut changed = false;
            for i in 0..lines.len() {
                let t = lines[i].trim();
                let header = ["def ", "class ", "if ", "elif ", "else", "for ",
                    "while ", "try", "except", "finally", "with "]
                    .iter()
                    .any(|s| t.starts_with(s));
                let next_indented = lines.get(i + 1)
                    .is_some_and(|n| n.starts_with("    ") || n.starts_with('\t'));
                if header && !t.ends_with(':') && !t.ends_with('\\') && next_indented {
                    fixed[i] = format!("{}:", lines[i].trim_end());
                    changed = true;
                }
            }
            if changed {
                push("missing-block-colon", fixed.join("\n"));
            }
        }
        Language::JavaScript | Language::TypeScript => {
            if code.contains("var ") {
                push("var-to-let", code.replace("var ", "let "));
            }
            if code.contains(" == ") || code.contains(" != ") {
                let repaired = code.lines().map(|l| {
                    if l.contains("== null") || l.contains("!= null")
                        || l.contains("== undefined") || l.contains("!= undefined") {
                        l.to_string()
                    } else {
                        l.replace(" == ", " === ").replace(" != ", " !== ")
                    }
                }).collect::<Vec<_>>().join("\n");
                push("loose-to-strict-equality", repaired);
            }
        }
        Language::Shell => {
            if code.lines().count() > 3 && !code.contains("set -e") {
                let repaired = if code.starts_with("#!") {
                    match code.find('\n') {
                        Some(nl) => format!("{}\nset -e{}", &code[..nl], &code[nl..]),
                        None => format!("{code}\nset -e\n"),
                    }
                } else {
                    format!("set -e\n{code}")
                };
                push("add-set-e", repaired);
            }
        }
        _ => {}
    }
    // Unclosed brackets at EOF (any language): append the missing
    // closers in reverse order, computed on string/comment-stripped
    // code so brackets inside literals do not count.
    {
        let stripped = strip_strings_comments(code, lang);
        let mut stack: Vec<char> = Vec::new();
        let mut balanced = true;
        for c in stripped.chars() {
            match c {
                '(' | '[' | '{' => stack.push(c),
                ')' | ']' | '}' => {
                    let want = match c { ')' => '(', ']' => '[', _ => '{' };
                    if stack.pop() != Some(want) {
                        balanced = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if balanced && !stack.is_empty() && stack.len() <= 8 {
            let closers: String = stack.iter().rev().map(|c| match c {
                '(' => ')',
                '[' => ']',
                _ => '}',
            }).collect();
            push("close-unclosed-brackets", format!("{}\n{closers}\n", code.trim_end()));
        }
    }
    out
}

/// Second-round repair candidates generated from verifier
/// feedback (the report's failing mechanisms/findings), not from
/// static shape alone: a function that returns None where tests
/// expect a value gets return/print fixes; a NameError finding
/// naming a missing import gets that import; an off-by-one
/// expected/got pair around a range gets the bound adjusted.
/// Candidates are re-verified by the caller like first-round ones.
pub fn feedback_repair_candidates(
    code: &str,
    lang: Language,
    report: &CodeVerificationReport,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut push = |name: &str, cand: String| {
        if cand != code && !out.iter().any(|(_, c)| *c == cand) && out.len() < 4 {
            out.push((name.to_string(), cand));
        }
    };
    let findings: String = report
        .results
        .iter()
        .flat_map(|r| r.findings.iter().cloned())
        .collect::<Vec<_>>()
        .join("\n")
        .to_lowercase();
    if lang == Language::Python {
        // Missing import named by the verifier (NameError: name
        // 'math' is not defined / undefined name).
        for module in ["math", "re", "collections", "itertools", "heapq", "bisect", "string"] {
            if findings.contains(module)
                && (findings.contains("not defined") || findings.contains("undefined")
                    || findings.contains("nameerror"))
                && !code.contains(&format!("import {module}"))
            {
                push(
                    "feedback-add-missing-import",
                    format!("import {module}\n{code}"),
                );
            }
        }
        // Returns None / prints instead of returning: last body
        // line is a print(...) or a bare expression/assignment in a
        // function with no return.
        let has_def = code.lines().any(|l| l.trim_start().starts_with("def "));
        let has_return = code.lines().any(|l| l.trim_start().starts_with("return"));
        if has_def && !has_return {
            let lines: Vec<&str> = code.lines().collect();
            if let Some((idx, last)) = lines
                .iter()
                .enumerate()
                .rev()
                .find(|(_, l)| !l.trim().is_empty())
            {
                let t = last.trim();
                let indent = &last[..last.len() - last.trim_start().len()];
                if t.starts_with("print(") && t.ends_with(')') {
                    let mut fixed: Vec<String> =
                        lines.iter().map(|l| l.to_string()).collect();
                    fixed[idx] = format!("{indent}return {}", &t[6..t.len() - 1]);
                    push("feedback-print-to-return", fixed.join("\n"));
                } else if let Some((name, _)) = t.split_once('=') {
                    let name = name.trim();
                    if !name.is_empty()
                        && name.chars().all(|c| c.is_alphanumeric() || c == '_')
                        && !t.contains("==")
                    {
                        push(
                            "feedback-return-last-assignment",
                            format!("{}\n{indent}return {name}", code.trim_end()),
                        );
                    }
                } else if !["def ", "class ", "if ", "for ", "while ", "return"].iter().any(|p| t.starts_with(p)) {
                    let mut fixed: Vec<String> =
                        lines.iter().map(|l| l.to_string()).collect();
                    fixed[idx] = format!("{indent}return {t}");
                    push("feedback-return-last-expression", fixed.join("\n"));
                }
            }
        }
        // Off-by-one around range(): expected/got differ by one in
        // findings and the code iterates a bare range(n).
        if findings.contains("expected") && code.contains("range(") {
            // range(x) -> range(x + 1) at the first site.
            if let Some(pos) = code.find("range(") {
                let rest = &code[pos + 6..];
                if let Some(close) = rest.find(')') {
                    let inner = &rest[..close];
                    if !inner.contains(',') && !inner.trim().is_empty() {
                        let cand = format!(
                            "{}range({} + 1){}",
                            &code[..pos],
                            inner.trim(),
                            &rest[close..]
                        );
                        push("feedback-range-plus-one", cand);
                    }
                }
            }
        }
    }
    out
}

/// Detect language from hint (fence tag / extension) or heuristics.
pub fn detect_language(code: &str, hint: Option<&str>) -> Language {
    if let Some(h) = hint {
        if let Some(l) = Language::from_hint(h) { return l; }
    }
    let c = code;
    let lower = c.to_ascii_lowercase();
    let score = |needles: &[&str]| needles.iter().filter(|n| c.contains(**n)).count();
    let mut best = (Language::Python, 0usize);
    let mut consider = |lang: Language, s: usize| {
        if s > best.1 { best = (lang, s); }
    };
    if lower.trim_start().starts_with("<!doctype html") || lower.contains("<html")
        || lower.contains("<div") || lower.contains("<body") {
        return Language::HtmlCss;
    }
    if c.trim_start().starts_with("(module") { return Language::Wat; }
    if c.contains("<?php") { return Language::Php; }
    if c.starts_with("#!") && (c.contains("bash") || c.contains("/sh")) {
        return Language::Shell;
    }
    consider(Language::Rust, score(&["fn ", "let mut", "impl ", "println!", "-> "])
        + usize::from(c.contains("::")));
    consider(Language::Go, score(&["func ", "package ", ":=", "fmt."]));
    consider(Language::Python, score(&["def ", "import ", "print(", "self", "elif "])
        + usize::from(c.lines().any(|l| l.trim_end().ends_with(':')
            && (l.trim_start().starts_with("def ") || l.trim_start().starts_with("if ")))));
    consider(Language::JavaScript, score(&["function ", "const ", "console.log", "=>", "var "]));
    consider(Language::TypeScript, score(&[": number", ": string", "interface ", ": boolean"]));
    consider(Language::Java, score(&["public class", "public static", "System.out", "void "]));
    consider(Language::Kotlin, score(&["fun ", "val ", "println("]));
    consider(Language::CSharp, score(&["using System", "Console.WriteLine", "namespace "]));
    consider(Language::Cpp, score(&["#include <iostream>", "std::", "cout"]));
    consider(Language::C, score(&["#include <stdio.h>", "printf(", "int main"]));
    consider(Language::Php, score(&["<?php", "$_GET", "$_POST", "echo $"]));
    consider(Language::Ruby, score(&["def ", "puts ", "end\n", "require "])
        .saturating_sub(usize::from(c.contains("self"))));
    consider(Language::Swift, score(&["func ", "let ", "var ", "print("])
        .saturating_sub(usize::from(c.contains("package "))));
    consider(Language::Lua, score(&["local ", "function ", "then", "end\n", "print("])
        .saturating_sub(usize::from(c.contains("const "))));
    consider(Language::Sql, score(&["SELECT ", "INSERT INTO", "UPDATE ", "DELETE FROM", "CREATE TABLE"]));
    consider(Language::Shell, score(&["#!/bin", "echo ", "fi\n", "done\n", "export "]));
    consider(Language::HtmlCss, score(&["{", "color:", "margin:", "display:"])
        .saturating_sub(usize::from(c.contains("function"))));
    best.0
}

// ------------------------------------------------------------- sandbox
//
// Separate-process harness. Three roles, three processes:
//   supervisor  this Rust process. Generates the per-job nonce
//               (OS randomness), spawns/mediates, and is the only
//               attester: a payload is trusted only when it arrives
//               as the evaluator's final message echoing the nonce,
//               or as a worker reply to a supervisor-issued call.
//   evaluator   trusted python3/node process holding the spec
//               (examples/property/contract expressions + expected
//               values) and the nonce. Candidate code never runs
//               there; candidate functions are proxies that RPC
//               through the supervisor to the worker.
//   worker      untrusted candidate process. Receives only the
//               candidate code and {call name, args} requests.
//               It never sees the spec, expected values, or nonce:
//               none are written to any file, environment, or
//               command line it can read (shim files contain no
//               secrets; headers travel over stdin pipes).
// Candidate stdout is redirected to the drained stderr noise pipe
// (python: fd-level; node: console-level) and is never parsed for
// a verdict, so printing a forged sentinel/payload verifies
// nothing. Setsid grandchildren are bounded by the worker's
// subreaper marking plus the supervisor descendant sweep in
// tool_sandbox (timeout, group kill, bounded join, output caps
// with a hard flood kill on every path).
//
// Honest bound: process isolation, NOT a kernel sandbox. The
// candidate runs as the same user: it can read same-user files
// outside the temp dir, signal same-user processes (denial of
// service fails verification closed), and use the network. A
// candidate that hijacks its own worker protocol can lie about a
// call's return value — equivalent to the function returning that
// value, and it still does not learn the expected result. What it
// cannot do is read the nonce/spec from files/env/cmdline, forge
// the evaluator attestation, or leave setsid grandchildren alive
// past the sweep (Linux).

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExecLang { Python, Node }

struct JobFailure {
    message: String,
    timed_out: bool,
    flood: bool,
    spawn_error: bool,
    stderr: String,
}
impl JobFailure {
    fn protocol(message: String, stderr: String) -> Self {
        JobFailure { message, timed_out: false, flood: false,
                     spawn_error: false, stderr }
    }
    fn timeout(timeout_ms: u64, stderr: String) -> Self {
        JobFailure {
            message: format!("timed out after {timeout_ms}ms (contained)"),
            timed_out: true, flood: false, spawn_error: false, stderr,
        }
    }
    fn flood(stderr: String) -> Self {
        JobFailure {
            message: "output flood contained (hard limit exceeded; tree killed)".into(),
            timed_out: false, flood: true, spawn_error: false, stderr,
        }
    }
    fn spawn(message: String) -> Self {
        JobFailure { message, timed_out: false, flood: false,
                     spawn_error: true, stderr: String::new() }
    }
    fn stderr_tail(&self) -> String {
        let last = self.stderr.lines().rev()
            .find(|l| !l.trim().is_empty()).unwrap_or("");
        if last.is_empty() { self.message.clone() } else { last.to_string() }
    }
}

const HARNESS_OUTPUT_CAP: usize = 128 * 1024;

fn make_harness_dir() -> Result<std::path::PathBuf, JobFailure> {
    for _ in 0..64 {
        let dir = std::env::temp_dir().join(format!(
            "keimkern-codeverify-{}-{}",
            std::process::id(),
            random_nonce_hex(8)));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let _ = std::fs::set_permissions(
                        &dir, std::fs::Permissions::from_mode(0o700));
                }
                return Ok(dir);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(JobFailure::spawn(format!("sandbox unavailable: {e}"))),
        }
    }
    Err(JobFailure::spawn("sandbox unavailable: could not create temp dir".into()))
}

/// Top-level JS names to capture from the candidate eval scope
/// (function/const/let/var/class declarations).
fn js_top_level_names(code: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for line in code.lines() {
        let t = line.trim();
        let rest = ["async function ", "function ", "const ", "let ",
                    "var ", "class "]
            .iter().find_map(|kw| t.strip_prefix(kw));
        if let Some(rest) = rest {
            let name: String = rest.chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '$')
                .collect();
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

fn harness_argv(lang: ExecLang, shim_path: &std::path::Path) -> Vec<String> {
    let shim = shim_path.to_string_lossy().into_owned();
    match lang {
        ExecLang::Python => vec!["python3".into(), "-I".into(), shim],
        ExecLang::Node => {
            // Node has no prctl; when python3 is available, launch
            // the worker through a tiny subreaper-marking exec shim
            // (script on cmdline, contains no secrets) so orphaned
            // setsid grandchildren reparent to the worker and the
            // supervisor sweep can kill them. Without python3 the
            // supervisor descendant tracking still applies.
            if cfg!(unix) && std::path::Path::new("/usr/bin/python3").is_file() {
                vec![
                    "python3".into(), "-I".into(), "-c".into(),
                    "import ctypes,os,sys; ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0); os.execvp(sys.argv[1],sys.argv[1:])".into(),
                    "node".into(), shim,
                ]
            } else {
                vec!["node".into(), shim]
            }
        }
    }
}

struct HarnessSession {
    proc: HarnessProcess,
    dir: std::path::PathBuf,
    defined: Vec<String>,
    values: serde_json::Value,
    ready_extra: serde_json::Value,
}

impl HarnessSession {
    /// Send one request line, await one reply line. Returns the
    /// parsed reply plus the raw line (forwarded verbatim to the
    /// evaluator so big integers etc. survive supervisor mediation
    /// without serde precision loss).
    fn request(&mut self, line: &str, deadline: Instant, timeout_ms: u64)
        -> Result<(serde_json::Value, String), JobFailure>
    {
        self.proc.send_line(line).map_err(|e| {
            JobFailure::protocol(e, self.proc.stderr_snapshot())
        })?;
        self.recv_reply(deadline, timeout_ms)
    }

    fn recv_reply(&mut self, deadline: Instant, timeout_ms: u64)
        -> Result<(serde_json::Value, String), JobFailure>
    {
        match self.proc.recv_line(deadline) {
            HarnessRecv::Line(line) => {
                let parsed = serde_json::from_str::<serde_json::Value>(&line)
                    .map_err(|_| JobFailure::protocol(
                        "candidate protocol violation: non-JSON reply line".into(),
                        self.proc.stderr_snapshot()))?;
                Ok((parsed, line))
            }
            HarnessRecv::TooLong => Err(JobFailure::protocol(
                "candidate protocol violation: reply line over cap".into(),
                self.proc.stderr_snapshot())),
            HarnessRecv::Closed => Err(JobFailure::protocol(
                "candidate process exited before replying".into(),
                self.proc.stderr_snapshot())),
            HarnessRecv::Timeout => Err(JobFailure::timeout(
                timeout_ms, self.proc.stderr_snapshot())),
            HarnessRecv::Flood => Err(JobFailure::flood(
                self.proc.stderr_snapshot())),
        }
    }

    fn call(&mut self, name: &str, args: &serde_json::Value,
            deadline: Instant, timeout_ms: u64)
        -> Result<(serde_json::Value, String), JobFailure>
    {
        let req = serde_json::json!({"op": "call", "name": name, "args": args});
        self.request(&req.to_string(), deadline, timeout_ms)
    }

    fn shutdown(mut self) {
        let _ = self.proc.send_line("{\"op\":\"shutdown\"}");
        let _ = self.proc.finish(Duration::from_millis(400));
        let _ = std::fs::remove_dir_all(&self.dir);
    }

    fn kill(mut self) {
        self.proc.kill_tree();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Spawn a worker/evaluator shim process and deliver its header
/// over the stdin pipe. The header is the only place candidate
/// code (worker) or spec+nonce (evaluator) exists outside
/// supervisor memory — never in a file, env, or cmdline.
fn spawn_harness(lang: ExecLang, shim_source: &str, shim_name: &str,
                 header: &serde_json::Value, deadline: Instant,
                 timeout_ms: u64, expect_ready: bool)
    -> Result<HarnessSession, JobFailure>
{
    let dir = make_harness_dir()?;
    let shim_path = dir.join(shim_name);
    if let Err(e) = std::fs::write(&shim_path, shim_source) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(JobFailure::spawn(format!("sandbox unavailable: {e}")));
    }
    let argv = harness_argv(lang, &shim_path);
    let proc = match HarnessProcess::spawn(&argv, &dir, HARNESS_OUTPUT_CAP) {
        Ok(p) => p,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&dir);
            return Err(JobFailure::spawn(e));
        }
    };
    let mut session = HarnessSession {
        proc, dir, defined: Vec::new(),
        values: serde_json::json!({}), ready_extra: serde_json::Value::Null,
    };
    if let Err(e) = session.proc.send_line(&header.to_string()) {
        let stderr = session.proc.stderr_snapshot();
        session.kill();
        return Err(JobFailure::protocol(e, stderr));
    }
    if expect_ready {
        let (ready, _raw) = match session.recv_reply(deadline, timeout_ms) {
            Ok(v) => v,
            Err(f) => {
                session.kill();
                return Err(f);
            }
        };
        if ready["op"] == "load_error" {
            let err = ready["err"].as_str().unwrap_or("load error").to_string();
            let stderr = session.proc.stderr_snapshot();
            session.kill();
            return Err(JobFailure::protocol(err, stderr));
        }
        if ready["op"] != "ready" {
            let stderr = session.proc.stderr_snapshot();
            session.kill();
            return Err(JobFailure::protocol(
                "candidate protocol violation: expected ready".into(), stderr));
        }
        session.defined = ready["defined"].as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string()))
                 .collect())
            .unwrap_or_default();
        session.values = ready["values"].clone();
        session.ready_extra = ready;
    }
    Ok(session)
}

fn spawn_worker(code: &str, lang: ExecLang, extra: serde_json::Value,
                deadline: Instant, timeout_ms: u64)
    -> Result<HarnessSession, JobFailure>
{
    let mut header = serde_json::json!({
        "code": code,
        "names": if lang == ExecLang::Node {
            js_top_level_names(code)
        } else {
            Vec::new()
        },
    });
    if let (Some(obj), Some(extra_obj)) =
        (header.as_object_mut(), extra.as_object())
    {
        for (k, v) in extra_obj {
            obj.insert(k.clone(), v.clone());
        }
    }
    let (shim, name) = match lang {
        ExecLang::Python => (PY_WORKER_SHIM, "worker.py"),
        ExecLang::Node => (JS_WORKER_SHIM, "worker.js"),
    };
    spawn_harness(lang, shim, name, &header, deadline, timeout_ms, true)
}

/// Run an evaluator job (examples/property/contract): worker holds
/// candidate code, evaluator holds spec + nonce, supervisor
/// mediates candidate calls and verifies the nonce echo on the
/// final attested result. Candidate output is never parsed.
fn run_evaluator_job(code: &str, lang: ExecLang, mut job: serde_json::Value,
                     timeout_ms: u64)
    -> Result<serde_json::Value, JobFailure>
{
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
    let mut worker = spawn_worker(code, lang, serde_json::json!({}),
                                  deadline, timeout_ms)?;
    let nonce = random_nonce_hex(16);
    if let Some(obj) = job.as_object_mut() {
        obj.insert("nonce".into(), serde_json::json!(nonce));
        obj.insert("defined".into(), serde_json::json!(worker.defined));
        obj.insert("values".into(), worker.values.clone());
    }
    let (shim, name) = match lang {
        ExecLang::Python => (PY_EVALUATOR_SHIM, "evaluator.py"),
        ExecLang::Node => (JS_EVALUATOR_SHIM, "evaluator.js"),
    };
    let mut evaluator = match spawn_harness(
        lang, shim, name, &job, deadline, timeout_ms, false)
    {
        Ok(e) => e,
        Err(f) => {
            worker.kill();
            return Err(f);
        }
    };
    let result = loop {
        let (msg, raw) = match evaluator.recv_reply(deadline, timeout_ms) {
            Ok(v) => v,
            Err(f) => break Err(f),
        };
        match msg["op"].as_str() {
            Some("call") => {
                // Forward the evaluator's call line verbatim to
                // the worker and the worker's reply verbatim back.
                match worker.request(&raw, deadline, timeout_ms) {
                    Ok((_reply, reply_raw)) => {
                        if let Err(e) = evaluator.proc.send_line(&reply_raw) {
                            break Err(JobFailure::protocol(
                                e, evaluator.proc.stderr_snapshot()));
                        }
                    }
                    Err(f) => break Err(f),
                }
            }
            Some("final") => {
                if msg["nonce"].as_str() != Some(nonce.as_str()) {
                    break Err(JobFailure::protocol(
                        "evaluator attestation nonce mismatch".into(),
                        evaluator.proc.stderr_snapshot()));
                }
                break Ok(msg["result"].clone());
            }
            _ => {
                break Err(JobFailure::protocol(
                    "evaluator protocol violation: unknown op".into(),
                    evaluator.proc.stderr_snapshot()));
            }
        }
    };
    match result {
        Ok(payload) => {
            worker.shutdown();
            // Evaluator exits after final; finish sweeps anyway.
            let dir = evaluator.dir.clone();
            let _ = evaluator.proc.finish(Duration::from_millis(400));
            let _ = std::fs::remove_dir_all(&dir);
            Ok(payload)
        }
        Err(f) => {
            worker.kill();
            evaluator.kill();
            Err(f)
        }
    }
}

fn value_json(v: &Value) -> serde_json::Value {
    match v {
        Value::Int(n) => serde_json::json!(n),
        Value::Str(s) => serde_json::json!(s),
        Value::Bool(b) => serde_json::json!(b),
        Value::None => serde_json::Value::Null,
        Value::List(items) => serde_json::json!(items),
    }
}


// Shim sources. These files contain no secrets: candidate code,
// spec, and nonce arrive over stdin pipes only. The worker shim
// additionally marks itself a child subreaper (python directly;
// node via the python exec shim in harness_argv) so setsid
// grandchildren orphaned by candidate code reparent to the worker
// and are swept by the supervisor instead of escaping to init.


const PY_WORKER_SHIM: &str = concat!(r#"
import os, sys, json, math
try:
    import ctypes
    ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)
except Exception:
    pass
_resp_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
def _send(obj):
    os.write(_resp_fd, (json.dumps(obj) + "\n").encode())
def _encode(v, depth=0):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return {"__cv_type": "float", "v": "nan"}
        if math.isinf(v):
            return {"__cv_type": "float", "v": "inf" if v > 0 else "-inf"}
        return v
    if depth > 8:
        return {"__cv_type": "repr", "repr": repr(v)[:512]}
    if isinstance(v, (list, tuple)):
        items = [_encode(x, depth + 1) for x in list(v)[:10000]]
        if isinstance(v, tuple):
            return {"__cv_type": "tuple", "items": items}
        return items
    if isinstance(v, (set, frozenset)):
        return {"__cv_type": "set",
                "items": [_encode(x, depth + 1) for x in list(v)[:10000]]}
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v):
            return {k: _encode(x, depth + 1) for k, x in list(v.items())[:10000]}
        return {"__cv_type": "pairs",
                "items": [[_encode(k, depth + 1), _encode(x, depth + 1)]
                          for k, x in list(v.items())[:10000]]}
    if isinstance(v, (bytes, bytearray)):
        return {"__cv_type": "bytes", "v": bytes(v)[:4096].decode("latin1")}
    return {"__cv_type": "repr", "repr": repr(v)[:512]}
def _decode(v):
    if isinstance(v, list):
        return [_decode(x) for x in v]
    if isinstance(v, dict):
        t = v.get("__cv_type")
        if t == "tuple":
            return tuple(_decode(x) for x in v["items"])
        if t == "set":
            return set(_decode(x) for x in v["items"])
        if t == "pairs":
            return {_decode(k): _decode(x) for k, x in v["items"]}
        if t == "float":
            return float(v["v"])
        if t == "bytes":
            return v["v"].encode("latin1")
        if t == "repr":
            return v["repr"]
        return {k: _decode(x) for k, x in v.items()}
    return v
def _err(e):
    return {"ok": False, "kind": type(e).__name__,
            "err": type(e).__name__ + ": " + str(e)[:512]}
"#, r#"
_header = json.loads(sys.stdin.readline())
_code = _header["code"]
_ns = {"__name__": "__candidate__"}
if _header.get("mode") == "coverage":
    _hit = set()
    def _tracer(frame, event, arg):
        if frame.f_code.co_filename == "<candidate>" and event == "line":
            _hit.add(frame.f_lineno)
        return _tracer
    def _cov_main():
        exec(compile(_code, "<candidate>", "exec"), _ns)
        for _lhs in _header.get("calls", []):
            try:
                eval(_lhs, _ns)
            except BaseException:
                pass
        _fn = _header.get("fn")
        if _fn:
            try:
                _ns[_fn["name"]](*[_decode(a) for a in _fn["args"]])
            except BaseException:
                pass
    try:
        sys.settrace(_tracer)
        try:
            _cov_main()
        finally:
            sys.settrace(None)
    except BaseException as _e:
        _send({"op": "load_error", "err": _err(_e)["err"]})
        sys.exit(0)
    _total = sum(1 for _l in _code.splitlines() if _l.strip())
    _send({"op": "ready", "defined": [], "values": {},
           "coverage": {"hit": len(_hit), "total": _total}})
else:
    try:
        exec(compile(_code, "<candidate>", "exec"), _ns)
    except BaseException as _e:
        _send({"op": "load_error", "err": _err(_e)["err"]})
        sys.exit(0)
    _defined = []
    _values = {}
    for _k, _v in list(_ns.items()):
        if _k.startswith("__"):
            continue
        if callable(_v):
            _defined.append(_k)
        else:
            _enc = _encode(_v)
            if not (isinstance(_enc, dict) and _enc.get("__cv_type") == "repr"):
                _values[_k] = _enc
    _send({"op": "ready", "defined": _defined, "values": _values})
for _line in sys.stdin:
    _line = _line.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
    except Exception:
        continue
    _op = _req.get("op")
    if _op == "shutdown":
        break
    if _op == "call":
        _fn = _ns.get(_req.get("name"))
        if not callable(_fn):
            _send({"ok": False, "kind": "NameError",
                   "err": "NameError: name %r is not defined" % (_req.get("name"),)})
            continue
        try:
            _v = _fn(*[_decode(a) for a in _req.get("args", [])])
            _send({"ok": True, "value": _encode(_v), "repr": repr(_v)[:1024]})
        except BaseException as _e:
            _send(_err(_e))
    elif _op == "scale":
        try:
            import time as _time
            _fn = _ns[_req["name"]]
            _times = []
            for _n in _req["sizes"]:
                def _arg(_n=_n):
                    return list(range(_n)) if _req.get("kind") == "list" else _n
                _fn(_arg())
                _best = None
                for _trial in range(3):
                    _reps = 1
                    while True:
                        _t0 = _time.perf_counter()
                        for _ in range(_reps):
                            _fn(_arg())
                        _dt = _time.perf_counter() - _t0
                        if _dt >= 0.03 or _reps > 100000:
                            break
                        _reps *= 4
                    _per = _dt * 1000.0 / _reps
                    _best = _per if _best is None else min(_best, _per)
                    if _per > 250:
                        break
                _times.append(_best)
            _send({"ok": True, "times": _times})
        except BaseException as _e:
            _send(_err(_e))
"#);

const PY_EVALUATOR_SHIM: &str = concat!(r#"
import os, sys, json, math
try:
    import ctypes
    ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)
except Exception:
    pass
_resp_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
def _send(obj):
    os.write(_resp_fd, (json.dumps(obj) + "\n").encode())
def _encode(v, depth=0):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return {"__cv_type": "float", "v": "nan"}
        if math.isinf(v):
            return {"__cv_type": "float", "v": "inf" if v > 0 else "-inf"}
        return v
    if depth > 8:
        return {"__cv_type": "repr", "repr": repr(v)[:512]}
    if isinstance(v, (list, tuple)):
        items = [_encode(x, depth + 1) for x in list(v)[:10000]]
        if isinstance(v, tuple):
            return {"__cv_type": "tuple", "items": items}
        return items
    if isinstance(v, (set, frozenset)):
        return {"__cv_type": "set",
                "items": [_encode(x, depth + 1) for x in list(v)[:10000]]}
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v):
            return {k: _encode(x, depth + 1) for k, x in list(v.items())[:10000]}
        return {"__cv_type": "pairs",
                "items": [[_encode(k, depth + 1), _encode(x, depth + 1)]
                          for k, x in list(v.items())[:10000]]}
    if isinstance(v, (bytes, bytearray)):
        return {"__cv_type": "bytes", "v": bytes(v)[:4096].decode("latin1")}
    return {"__cv_type": "repr", "repr": repr(v)[:512]}
def _decode(v):
    if isinstance(v, list):
        return [_decode(x) for x in v]
    if isinstance(v, dict):
        t = v.get("__cv_type")
        if t == "tuple":
            return tuple(_decode(x) for x in v["items"])
        if t == "set":
            return set(_decode(x) for x in v["items"])
        if t == "pairs":
            return {_decode(k): _decode(x) for k, x in v["items"]}
        if t == "float":
            return float(v["v"])
        if t == "bytes":
            return v["v"].encode("latin1")
        if t == "repr":
            return v["repr"]
        return {k: _decode(x) for k, x in v.items()}
    return v
"#, r#"
_header = json.loads(sys.stdin.readline())
_exc_cache = {}
def _raise_kind(kind, msg):
    cls = _exc_cache.get(kind)
    if cls is None:
        cls = type(kind, (Exception,), {})
        _exc_cache[kind] = cls
    raise cls(msg)
def _call_candidate(name, args):
    _send({"op": "call", "name": name,
           "args": [_encode(a) for a in args]})
    _reply = json.loads(sys.stdin.readline())
    if _reply.get("ok"):
        return _decode(_reply.get("value"))
    _kind = _reply.get("kind", "RuntimeError")
    _msg = _reply.get("err", "candidate error")
    if _msg.startswith(_kind + ": "):
        _msg = _msg[len(_kind) + 2:]
    _raise_kind(_kind, _msg)
_ns = {}
for _k, _v in _header.get("values", {}).items():
    _ns[_k] = _decode(_v)
for _name in _header.get("defined", []):
    _ns[_name] = (lambda *a, _n=_name: _call_candidate(_n, a))
_kind = _header["kind"]
if _kind == "examples":
    _results = []
    for _lhs, _rhs in _header["examples"]:
        try:
            _got = eval(_lhs, _ns)
            _want = eval(_rhs, _ns)
            _results.append({"ok": _got == _want,
                             "got": repr(_got)[:512],
                             "want": repr(_want)[:512]})
        except BaseException as _e:
            _results.append({"ok": False,
                             "err": type(_e).__name__ + ": " + str(_e)[:512]})
    _result = _results
elif _kind == "property":
    _bad = []
    for _i, (_x, _y) in enumerate(_header["cases"]):
        _env = dict(_ns)
        _env["x"] = _x
        _env["y"] = _y
        try:
            if not eval(_header["expr"], _env):
                _bad.append({"i": _i, "x": _x, "y": _y,
                             "err": "property false"})
        except BaseException as _e:
            _bad.append({"i": _i, "x": _x, "y": _y,
                         "err": type(_e).__name__ + ": " + str(_e)[:512]})
    _result = _bad
elif _kind == "contract":
    _bad = []
    _checked = 0
    for _row in _header["rows"]:
        _binds = dict(zip(_header["params"], _row["args"]))
        _env = dict(_ns)
        _env.update(_binds)
        try:
            if eval(_header["pre"], _env):
                _checked += 1
                _res = _call_candidate(
                    _header["name"],
                    [_binds[p] for p in _header["params"]])
                _env["result"] = _res
                if not eval(_header["post"], _env):
                    _bad.append({"kind": "post", "args": _row["args_str"],
                                 "result": repr(_res)[:512]})
                if not eval(_header["invariant"], _env):
                    _bad.append({"kind": "invariant",
                                 "args": _row["args_str"],
                                 "result": repr(_res)[:512]})
        except BaseException as _e:
            _bad.append({"kind": "exception", "args": _row["args_str"],
                         "result": type(_e).__name__ + ": " + str(_e)[:512]})
    _result = {"bad": _bad, "checked": _checked}
else:
    _result = None
_send({"op": "final", "nonce": _header["nonce"], "result": _result})
"#);


const JS_WORKER_SHIM: &str = concat!(r#"
const fs = require('fs');
let _buf = '';
const _chunk = Buffer.alloc(65536);
function _readline() {
  while (!_buf.includes('\n')) {
    const n = fs.readSync(0, _chunk, 0, _chunk.length, null);
    if (n === 0) return null;
    _buf += _chunk.toString('utf8', 0, n);
  }
  const i = _buf.indexOf('\n');
  const line = _buf.slice(0, i);
  _buf = _buf.slice(i + 1);
  return line;
}
console.log = (...a) => process.stderr.write(a.map(String).join(' ') + '\n');
console.info = console.log;
console.debug = console.log;
function _send(obj) { fs.writeSync(1, JSON.stringify(obj) + '\n'); }
function _encode(v, depth) {
  depth = depth || 0;
  if (v === undefined) return {__cv_type: 'undefined'};
  if (typeof v === 'bigint') return {__cv_type: 'bigint', v: v.toString()};
  if (typeof v === 'number' && !Number.isFinite(v)) {
    return {__cv_type: 'float', v: String(v)};
  }
  if (v === null || typeof v === 'boolean' || typeof v === 'number' ||
      typeof v === 'string') return v;
  if (depth > 8) return {__cv_type: 'repr', repr: String(v).slice(0, 512)};
  if (Array.isArray(v)) return v.slice(0, 10000).map(x => _encode(x, depth + 1));
  if (typeof v === 'object') {
    if (typeof v.then === 'function') return {};
    const out = {};
    for (const k of Object.keys(v).slice(0, 10000)) {
      try { out[k] = _encode(v[k], depth + 1); } catch (e) { out[k] = null; }
    }
    return out;
  }
  return {__cv_type: 'repr', repr: String(v).slice(0, 512)};
}
function _decode(v) {
  if (Array.isArray(v)) return v.map(_decode);
  if (v && typeof v === 'object') {
    if (v.__cv_type === 'undefined') return undefined;
    if (v.__cv_type === 'bigint') return BigInt(v.v);
    if (v.__cv_type === 'float') return Number(v.v);
    if (v.__cv_type === 'repr') return v.repr;
    const out = {};
    for (const k of Object.keys(v)) out[k] = _decode(v[k]);
    return out;
  }
  return v;
}
function _err(e) {
  const kind = (e && e.constructor && e.constructor.name) || 'Error';
  const msg = (e && e.message) || String(e);
  return {ok: false, kind: kind, err: kind + ': ' + String(msg).slice(0, 512)};
}
"#, r#"
const _header = JSON.parse(_readline());
const _names = _header.names || [];
const _capture = _names.map(n =>
  JSON.stringify(n) + ': (typeof ' + n + " !== 'undefined' ? " + n + ' : undefined)'
).join(',');
let _ns;
try {
  _ns = eval(_header.code + '\n;({' + _capture + '})');
} catch (e) {
  _send({op: 'load_error', err: _err(e).err});
  process.exit(0);
}
const _defined = [];
const _values = {};
for (const k of Object.keys(_ns)) {
  if (_ns[k] === undefined) continue;
  if (typeof _ns[k] === 'function') _defined.push(k);
  else {
    const enc = _encode(_ns[k]);
    if (!(enc && typeof enc === 'object' && enc.__cv_type === 'repr')) {
      _values[k] = enc;
    }
  }
}
_send({op: 'ready', defined: _defined, values: _values});
let _line;
while ((_line = _readline()) !== null) {
  if (!_line.trim()) continue;
  let _req;
  try { _req = JSON.parse(_line); } catch (e) { continue; }
  if (_req.op === 'shutdown') break;
  if (_req.op === 'call') {
    const fn = _ns[_req.name];
    if (typeof fn !== 'function') {
      _send({ok: false, kind: 'ReferenceError',
             err: 'ReferenceError: ' + _req.name + ' is not defined'});
      continue;
    }
    try {
      const v = fn(...(_req.args || []).map(_decode));
      let repr;
      try { repr = JSON.stringify(v); } catch (e) { repr = undefined; }
      if (repr === undefined) repr = String(v);
      _send({ok: true, value: _encode(v), repr: String(repr).slice(0, 1024)});
    } catch (e) {
      _send(_err(e));
    }
  } else if (_req.op === 'scale') {
    try {
      const fn = _ns[_req.name];
      const times = [];
      for (const n of _req.sizes) {
        const mkArg = () => _req.kind === 'list'
          ? Array.from({length: n}, (_, i) => i) : n;
        fn(mkArg());
        let best = Infinity;
        for (let trial = 0; trial < 3; trial++) {
          let reps = 1;
          let dt = 0;
          while (true) {
            const t0 = performance.now();
            for (let i = 0; i < reps; i++) fn(mkArg());
            dt = performance.now() - t0;
            if (dt >= 30 || reps > 100000) break;
            reps *= 4;
          }
          const per = dt / reps;
          if (per < best) best = per;
          if (per > 250) break;
        }
        times.push(best);
      }
      _send({ok: true, times: times});
    } catch (e) {
      _send(_err(e));
    }
  }
}
"#);

const JS_EVALUATOR_SHIM: &str = concat!(r#"
const fs = require('fs');
let _buf = '';
const _chunk = Buffer.alloc(65536);
function _readline() {
  while (!_buf.includes('\n')) {
    const n = fs.readSync(0, _chunk, 0, _chunk.length, null);
    if (n === 0) return null;
    _buf += _chunk.toString('utf8', 0, n);
  }
  const i = _buf.indexOf('\n');
  const line = _buf.slice(0, i);
  _buf = _buf.slice(i + 1);
  return line;
}
console.log = (...a) => process.stderr.write(a.map(String).join(' ') + '\n');
console.info = console.log;
console.debug = console.log;
function _send(obj) { fs.writeSync(1, JSON.stringify(obj) + '\n'); }
function _encode(v, depth) {
  depth = depth || 0;
  if (v === undefined) return {__cv_type: 'undefined'};
  if (typeof v === 'bigint') return {__cv_type: 'bigint', v: v.toString()};
  if (typeof v === 'number' && !Number.isFinite(v)) {
    return {__cv_type: 'float', v: String(v)};
  }
  if (v === null || typeof v === 'boolean' || typeof v === 'number' ||
      typeof v === 'string') return v;
  if (depth > 8) return {__cv_type: 'repr', repr: String(v).slice(0, 512)};
  if (Array.isArray(v)) return v.slice(0, 10000).map(x => _encode(x, depth + 1));
  if (typeof v === 'object') {
    if (typeof v.then === 'function') return {};
    const out = {};
    for (const k of Object.keys(v).slice(0, 10000)) {
      try { out[k] = _encode(v[k], depth + 1); } catch (e) { out[k] = null; }
    }
    return out;
  }
  return {__cv_type: 'repr', repr: String(v).slice(0, 512)};
}
function _decode(v) {
  if (Array.isArray(v)) return v.map(_decode);
  if (v && typeof v === 'object') {
    if (v.__cv_type === 'undefined') return undefined;
    if (v.__cv_type === 'bigint') return BigInt(v.v);
    if (v.__cv_type === 'float') return Number(v.v);
    if (v.__cv_type === 'repr') return v.repr;
    const out = {};
    for (const k of Object.keys(v)) out[k] = _decode(v[k]);
    return out;
  }
  return v;
}
function _err(e) {
  const kind = (e && e.constructor && e.constructor.name) || 'Error';
  const msg = (e && e.message) || String(e);
  return {ok: false, kind: kind, err: kind + ': ' + String(msg).slice(0, 512)};
}
"#, r#"
const _header = JSON.parse(_readline());
function _callCandidate(name, args) {
  _send({op: 'call', name: name, args: args.map(a => _encode(a))});
  const reply = JSON.parse(_readline());
  if (reply.ok) return _decode(reply.value);
  const e = new Error(reply.err || 'candidate error');
  e.name = reply.kind || 'Error';
  throw e;
}
const _ns = {};
for (const k of Object.keys(_header.values || {})) {
  _ns[k] = _decode(_header.values[k]);
}
for (const name of _header.defined || []) {
  _ns[name] = (...args) => _callCandidate(name, args);
}
function _evalExpr(expr, extra) {
  const env = Object.assign({}, _ns, extra || {});
  const names = Object.keys(env);
  const fn = new Function(...names, 'return (' + expr + ');');
  return fn(...names.map(n => env[n]));
}
let _result = null;
if (_header.kind === 'examples') {
  _result = [];
  for (const [lhs, rhs] of _header.examples) {
    try {
      const got = _evalExpr(lhs);
      const want = _evalExpr(rhs);
      const ok = Object.is(got, want) ||
        JSON.stringify(got) === JSON.stringify(want);
      _result.push({ok: ok, got: String(JSON.stringify(got)),
                    want: String(JSON.stringify(want))});
    } catch (e) {
      _result.push({ok: false, err: _err(e).err});
    }
  }
} else if (_header.kind === 'property') {
  _result = [];
  _header.cases.forEach(([x, y], i) => {
    try {
      if (!_evalExpr(_header.expr, {x: x, y: y})) {
        _result.push({i: i, x: x, y: y, err: 'property false'});
      }
    } catch (e) {
      _result.push({i: i, x: x, y: y, err: _err(e).err});
    }
  });
} else if (_header.kind === 'contract') {
  const bad = [];
  let checked = 0;
  for (const row of _header.rows) {
    const binds = {};
    _header.params.forEach((p, i) => { binds[p] = row.args[i]; });
    try {
      if (_evalExpr(_header.pre, binds)) {
        checked++;
        const result = _callCandidate(
          _header.name, _header.params.map(p => binds[p]));
        const env = Object.assign({}, binds, {result: result});
        if (!_evalExpr(_header.post, env)) {
          bad.push({kind: 'post', args: row.args_str,
                    result: String(JSON.stringify(result))});
        }
        if (!_evalExpr(_header.invariant, env)) {
          bad.push({kind: 'invariant', args: row.args_str,
                    result: String(JSON.stringify(result))});
        }
      }
    } catch (e) {
      bad.push({kind: 'exception', args: row.args_str,
                result: _err(e).err});
    }
  }
  _result = {bad: bad, checked: checked};
}
_send({op: 'final', nonce: _header.nonce, result: _result});
"#);

// ------------------------------------------------- function discovery
#[derive(Clone, Debug)]
struct FnSig { name: String, params: Vec<String> }
fn split_params(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|p| p.trim().split([':', '=', ' ']).next().unwrap_or("")
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '$')
            .to_string())
        .filter(|p| !p.is_empty() && p != "self" && p != "this")
        .collect()
}
/// First top-level function definition (the unit under test).
fn discover_fn(code: &str, lang: Language) -> Option<FnSig> {
    for line in code.lines() {
        let t = line.trim();
        let (name, params) = match lang {
            Language::Python | Language::Ruby if t.starts_with("def ") => {
                let rest = &t[4..];
                let name = rest.split('(').next()?.trim().to_string();
                let params = rest.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            Language::JavaScript | Language::TypeScript | Language::Lua
                if t.starts_with("function ") => {
                let rest = &t[9..];
                let name = rest.split('(').next()?.trim().to_string();
                let params = rest.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            Language::JavaScript | Language::TypeScript
                if (t.starts_with("const ") || t.starts_with("let "))
                    && t.contains("=>") => {
                let rest = t.split_whitespace().nth(1)?;
                let name = rest.trim_end_matches('=').to_string();
                let params = t.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            Language::Rust if t.contains("fn ") => {
                let rest = t.split("fn ").nth(1)?;
                let name = rest.split('(').next()?.trim().to_string();
                let params = rest.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            Language::Go | Language::Swift if t.starts_with("func ") => {
                let rest = &t[5..];
                let name = rest.split('(').next()?.trim().to_string();
                let params = rest.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            Language::Kotlin if t.starts_with("fun ") => {
                let rest = &t[4..];
                let name = rest.split('(').next()?.trim().to_string();
                let params = rest.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            Language::Php if t.contains("function ") => {
                let rest = t.split("function ").nth(1)?;
                let name = rest.split('(').next()?.trim().to_string();
                let params = rest.split('(').nth(1)
                    .and_then(|s| s.split(')').next()).unwrap_or("");
                (name, split_params(params))
            }
            _ => continue,
        };
        if !name.is_empty()
            && name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '$') {
            return Some(FnSig { name, params });
        }
    }
    None
}

/// Trivially-safe TypeScript type stripping: removes `: Type`
/// annotations in parameter lists, return position, and variable
/// declarations when no interfaces/enums/generics/casts are present.
/// Returns None (static-only) when stripping is not obviously safe.
fn strip_typescript(code: &str) -> Option<String> {
    for bad in ["interface ", "enum ", " as ", "<T>", "implements ",
                "namespace ", "declare ", "readonly ", "abstract "] {
        if code.contains(bad) { return None; }
    }
    let mut out = String::with_capacity(code.len());
    for line in code.lines() {
        let mut l = line.to_string();
        // Return-type annotation: `) : Type {` / `): Type =>`
        if let Some(close) = l.find("):") {
            if let Some(brace) = l[close..].find(['{', '=']) {
                let between = &l[close + 2..close + brace];
                if between.trim().chars()
                    .all(|c| c.is_alphanumeric() || " _<>[]|".contains(c)) {
                    l = format!("{}) {}", &l[..close], &l[close + brace..]);
                }
            }
        }
        // Parameter / variable annotations: `: Type` before , ) = ;
        let mut rebuilt = String::new();
        let chars: Vec<char> = l.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == ':' && i > 0
                && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_'
                    || chars[i - 1] == '?' || chars[i - 1] == ' ')
            {
                // Look ahead: type name then , ) = ; or newline end.
                let mut j = i + 1;
                while j < chars.len() && chars[j] == ' ' { j += 1; }
                let type_start = j;
                while j < chars.len()
                    && (chars[j].is_alphanumeric() || "_<>[]|".contains(chars[j])) {
                    j += 1;
                }
                let ty: String = chars[type_start..j].iter().collect();
                let after = chars.get(j).copied();
                let known = ["number", "string", "boolean", "any", "void",
                             "unknown", "object", "bigint", "symbol"];
                let looks_type = known.contains(&ty.trim_end_matches("[]"))
                    || ty.chars().next().is_some_and(|c| c.is_uppercase());
                if looks_type && matches!(after, Some(',') | Some(')') | Some('=') | Some(';') | None) {
                    i = j; // drop `: Type`
                    continue;
                }
            }
            rebuilt.push(chars[i]);
            i += 1;
        }
        out.push_str(rebuilt.trim_end());
        out.push('\n');
    }
    // Any remaining annotation-shaped colon in a signature = unsafe.
    if out.lines().any(|l| {
        (l.contains("function") || l.contains("=>"))
            && l.contains(": number") || l.contains(": string")
    }) {
        return None;
    }
    Some(out)
}

// ------------------------------------------------------------------ spec
#[derive(Clone, Debug, Default)]
struct Spec {
    examples: Vec<(String, String)>, // (call expr, expected expr)
    property: Option<String>,
    pre: Option<String>,
    post: Option<String>,
    invariant: Option<String>,
    symbolic: Option<String>,
    complexity: Option<String>,
}
fn parse_spec(spec: Option<&str>, code: &str) -> Spec {
    let mut s = Spec::default();
    let feed = |line: &str, s: &mut Spec| {
        let t = line.trim().trim_start_matches(['/', '#', '-', '*', ' ']);
        for (key, slot) in [("property:", 0), ("pre:", 1), ("post:", 2),
                            ("invariant:", 3), ("symbolic:", 4),
                            ("complexity:", 5)] {
            if let Some(rest) = t.strip_prefix(key) {
                let v = rest.trim().trim_end_matches("*/").trim().to_string();
                match slot {
                    0 => s.property = Some(v),
                    1 => s.pre = Some(v),
                    2 => s.post = Some(v),
                    3 => s.invariant = Some(v),
                    4 => s.symbolic = Some(v),
                    _ => s.complexity = Some(v),
                }
                return;
            }
        }
        if let Some((lhs, rhs)) = t.split_once("==") {
            let (lhs, rhs) = (lhs.trim(), rhs.trim());
            if lhs.contains('(') && !rhs.is_empty() {
                s.examples.push((lhs.to_string(), rhs.to_string()));
            }
        } else if let Some((lhs, rhs)) = t.split_once("->") {
            let (lhs, rhs) = (lhs.trim(), rhs.trim());
            if lhs.contains('(') && !rhs.is_empty() {
                s.examples.push((lhs.to_string(), rhs.to_string()));
            }
        }
    };
    if let Some(spec) = spec {
        for line in spec.lines() { feed(line, &mut s); }
    }
    // Contracts declared in code comments.
    for line in code.lines() {
        let t = line.trim_start();
        if t.starts_with("//") || t.starts_with('#') || t.starts_with("--")
            || t.starts_with("/*") || t.starts_with('*') {
            feed(line, &mut s);
        }
    }
    s
}

// ------------------------------------------------------------ test values
#[derive(Clone, Debug)]
enum Value { Int(i64), Str(String), Bool(bool), None, List(Vec<i64>) }
impl Value {
    fn describe(&self) -> String {
        match self {
            Value::Int(n) => n.to_string(),
            Value::Str(s) => format!("{s:?}"),
            Value::Bool(b) => b.to_string(),
            Value::None => "None/null".into(),
            Value::List(v) => format!("{v:?}"),
        }
    }
}
fn gen_value(rng: &mut Rng, edge: bool) -> Value {
    if edge {
        return match rng.below(8) {
            0 => Value::Int(0),
            1 => Value::Int(-1),
            2 => Value::Int(i64::MAX / 2),
            3 => Value::Str(String::new()),
            4 => Value::Str("a'b\"; DROP TABLE users;--".into()),
            5 => Value::None,
            6 => Value::List(vec![]),
            _ => Value::List(vec![3, -1, 0, 7]),
        };
    }
    match rng.below(6) {
        0..=2 => Value::Int(rng.int_range(-20, 20)),
        3 => Value::Str(["hello", "abc", "x", "42"][rng.below(4) as usize].into()),
        4 => Value::List((0..rng.below(5)).map(|_| rng.int_range(-9, 9)).collect()),
        _ => Value::Bool(rng.below(2) == 0),
    }
}
fn sample_inputs(arity: usize, rng: &mut Rng, n: usize, edge: bool)
    -> Vec<Vec<Value>> {
    (0..n).map(|_| (0..arity).map(|_| gen_value(rng, edge)).collect()).collect()
}

// ------------------------------------------------- 1. static analysis
fn check_static(code: &str, lang: Language, cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let mut findings: Vec<String> = Vec::new();
    let stripped = strip_strings_comments(code, lang);
    // Balanced delimiters (string/comment aware).
    if lang != Language::HtmlCss {
        let mut stack: Vec<(char, usize)> = Vec::new();
        for (ln, line) in stripped.lines().enumerate() {
            for ch in line.chars() {
                match ch {
                    '(' | '[' | '{' => stack.push((ch, ln + 1)),
                    ')' | ']' | '}' => {
                        let want = match ch { ')' => '(', ']' => '[', _ => '{' };
                        match stack.pop() {
                            Some((open, _)) if open == want => {}
                            _ => findings.push(format!(
                                "line {}: unmatched '{ch}'", ln + 1)),
                        }
                    }
                    _ => {}
                }
            }
        }
        for (open, ln) in stack.iter().take(4) {
            findings.push(format!("line {ln}: unclosed '{open}'"));
        }
    }
    // Unterminated string literal on a line (heuristic, single-line langs).
    if !matches!(lang, Language::HtmlCss | Language::Shell) {
        for (ln, line) in code.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("//") || t.starts_with('#') { continue; }
            let dq = t.matches('"').count() - t.matches("\\\"").count();
            if dq % 2 == 1 && !t.contains("\"\"\"") && !t.contains("'''") {
                findings.push(format!("line {}: unterminated string literal", ln + 1));
            }
        }
    }
    // Unreachable code after return (same block, next line).
    let lines: Vec<&str> = stripped.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if (t.starts_with("return ") || t == "return" || t.starts_with("return;"))
            && lang != Language::HtmlCss
        {
            if let Some(next) = lines.get(i + 1) {
                let nt = next.trim();
                let indent = |s: &str| s.len() - s.trim_start().len();
                if !nt.is_empty() && !nt.starts_with(['}', ')', ']', 'e'])
                    && indent(next) >= indent(line)
                    && !nt.starts_with("case ") && !nt.starts_with("default")
                {
                    findings.push(format!(
                        "line {}: unreachable code after return", i + 2));
                }
            }
        }
    }
    // Duplicate top-level function definitions.
    if let Some(sig) = discover_fn(code, lang) {
        let defs = code.matches(&format!("{}(", sig.name)).count();
        let def_lines = code.lines().filter(|l| {
            let t = l.trim();
            (t.starts_with("def ") || t.starts_with("function ")
                || t.contains("fn ") || t.starts_with("func "))
                && t.contains(&format!("{}(", sig.name))
        }).count();
        let _ = defs;
        if def_lines > 1 {
            findings.push(format!(
                "function '{}' defined {def_lines} times (later definition shadows earlier)",
                sig.name));
        }
    }
    // Assignment inside condition (C-family / JS / PHP).
    if matches!(lang, Language::C | Language::Cpp | Language::Java
        | Language::JavaScript | Language::TypeScript | Language::Php
        | Language::CSharp) {
        for (ln, line) in stripped.lines().enumerate() {
            let t = line.trim();
            if (t.starts_with("if (") || t.starts_with("if(")
                || t.starts_with("while (") || t.starts_with("while("))
                && t.contains('=') && !t.contains("==") && !t.contains("!=")
                && !t.contains("<=") && !t.contains(">=")
            {
                findings.push(format!(
                    "line {}: assignment '=' inside condition (meant '=='?)", ln + 1));
            }
        }
    }
    // Per-language lint rules.
    let rule = |findings: &mut Vec<String>, needle: &str, msg: &str| {
        if let Some(ln) = line_of(code, needle) {
            findings.push(format!("line {ln}: {msg}"));
        }
    };
    match lang {
        Language::Python => {
            for (ln, line) in code.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("def ") && (t.contains("=[]") || t.contains("={}")
                    || t.contains("= []") || t.contains("= {}")) {
                    findings.push(format!(
                        "line {}: mutable default argument (shared across calls)", ln + 1));
                }
                if t == "except:" || t == "except :" {
                    findings.push(format!(
                        "line {}: bare except swallows all errors incl. KeyboardInterrupt", ln + 1));
                }
                if t == "pass" && ln > 0
                    && code.lines().nth(ln - 1).is_some_and(|p| p.trim().starts_with("except")) {
                    findings.push(format!(
                        "line {}: exception silently swallowed (except: pass)", ln + 1));
                }
            }
        }
        Language::JavaScript | Language::TypeScript => {
            rule(&mut findings, "var ", "var is function-scoped/hoisted; prefer let/const");
            if code.contains("== null") || code.contains("== undefined")
                || code.contains("!= null") {
                // == null is idiomatic; only flag loose equality elsewhere.
            }
            for (ln, line) in stripped.lines().enumerate() {
                if line.contains(" == ") && !line.contains("null")
                    && !line.contains("undefined") {
                    findings.push(format!(
                        "line {}: loose equality '==' coerces types; use '==='", ln + 1));
                    break;
                }
            }
            rule(&mut findings, "catch {}", "empty catch swallows errors");
            rule(&mut findings, "catch(e) {}", "empty catch swallows errors");
            rule(&mut findings, "catch (e) {}", "empty catch swallows errors");
        }
        Language::Rust => {
            rule(&mut findings, ".unwrap()", "unwrap() panics on None/Err; handle the error");
            rule(&mut findings, ".expect(", "expect() panics on None/Err; handle the error");
            rule(&mut findings, "panic!(", "explicit panic! in library path");
            rule(&mut findings, "todo!()", "todo!() placeholder left in code");
            rule(&mut findings, "unsafe {", "unsafe block requires justification/audit");
        }
        Language::C | Language::Cpp => {
            rule(&mut findings, "gets(", "gets() has no bounds checking (buffer overflow)");
            rule(&mut findings, "strcpy(", "strcpy() unbounded copy; use strncpy/strlcpy");
            rule(&mut findings, "strcat(", "strcat() unbounded append; use strncat");
            rule(&mut findings, "sprintf(", "sprintf() unbounded; use snprintf");
            if lang == Language::Cpp {
                rule(&mut findings, "using namespace std",
                     "using namespace std pollutes global namespace");
                if code.contains("new ") && !code.contains("delete")
                    && !code.contains("unique_ptr") && !code.contains("shared_ptr") {
                    findings.push("raw new without delete/smart pointer (leak)".into());
                }
            }
        }
        Language::Java | Language::CSharp => {
            rule(&mut findings, "catch (Exception e) {}", "empty catch swallows errors");
            rule(&mut findings, "catch(Exception e){}", "empty catch swallows errors");
            rule(&mut findings, "catch {}", "empty catch swallows errors");
            rule(&mut findings, ".printStackTrace()", "printStackTrace is not error handling/logging");
        }
        Language::Kotlin => {
            rule(&mut findings, "!!", "force-unwrap !! throws NPE; use ?. or ?: ");
        }
        Language::Go => {
            for (ln, line) in code.lines().enumerate() {
                if line.contains(", _ :=") || line.contains(", _ =") {
                    findings.push(format!(
                        "line {}: return value discarded with '_' (ignored error?)", ln + 1));
                }
            }
            rule(&mut findings, "panic(", "panic in library path; return an error");
        }
        Language::Swift => {
            for (ln, line) in stripped.lines().enumerate() {
                let t = line.trim();
                if t.ends_with('!') && !t.starts_with("//")
                    && (t.contains('=') || t.contains('(')) && !t.contains("!=") {
                    findings.push(format!(
                        "line {}: force-unwrap '!' crashes on nil", ln + 1));
                    break;
                }
            }
            rule(&mut findings, "try!", "try! crashes on thrown error");
        }
        Language::Php => {
            rule(&mut findings, "error_reporting(0)", "error reporting disabled hides failures");
        }
        Language::Ruby => {
            rule(&mut findings, "rescue nil", "rescue nil swallows errors");
        }
        Language::Lua => {
            // Implicit globals: assignment at top level without local.
            for (ln, line) in code.lines().enumerate() {
                let t = line.trim();
                if !line.starts_with([' ', '\t']) && t.contains(" = ")
                    && !t.starts_with("local ") && !t.starts_with("function")
                    && t.split(" = ").next().is_some_and(|lhs|
                        lhs.chars().all(|c| c.is_alphanumeric() || c == '_')) {
                    findings.push(format!(
                        "line {}: implicit global assignment (missing local)", ln + 1));
                    break;
                }
            }
        }
        Language::Sql => {
            let upper = code.to_ascii_uppercase();
            for kw in ["DELETE FROM", "UPDATE "] {
                if let Some(pos) = upper.find(kw) {
                    let stmt = &upper[pos..];
                    let end = stmt.find(';').unwrap_or(stmt.len());
                    if !stmt[..end].contains("WHERE") {
                        findings.push(format!(
                            "{} without WHERE affects every row",
                            kw.trim()));
                    }
                }
            }
            if upper.contains("SELECT *") {
                findings.push("SELECT * is fragile against schema changes; name columns".into());
            }
        }
        Language::HtmlCss => {
            findings.extend(html_css_static(code));
        }
        Language::Shell => {
            for (ln, line) in code.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("rm ") && t.contains(" -rf") || t.starts_with("rm -rf") {
                    if t.contains('$') && !t.contains("\"$") {
                        findings.push(format!(
                            "line {}: rm -rf with unquoted variable (word-splitting/glob risk)", ln + 1));
                    }
                }
                if t.contains("curl") && t.contains("| sh")
                    || t.contains("curl") && t.contains("| bash")
                    || t.contains("wget") && t.contains("| sh") {
                    findings.push(format!(
                        "line {}: piping remote script straight into a shell", ln + 1));
                }
            }
            if code.lines().count() > 3 && !code.contains("set -e") {
                findings.push("script without 'set -e' continues after failures".into());
            }
        }
        Language::Wat => {
            findings.extend(wat_static(code));
        }
    }
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    let evidence = format!(
        "static-only: tokenizer/AST-shape checks for {} (delimiters, unreachable, duplicates, {} lint rules)",
        lang.name(), lang.name());
    MechanismResult::new(Mechanism::StaticAnalysis, status,
                         cfg.cap(findings), evidence, started)
}

fn html_css_static(code: &str) -> Vec<String> {
    let mut findings = Vec::new();
    let lower = code.to_ascii_lowercase();
    // Tag balance for common container tags.
    for tag in ["div", "span", "p", "section", "article", "ul", "ol", "li",
                "table", "form", "button", "a", "body", "html", "head",
                "header", "footer", "main", "nav"] {
        let open = lower.matches(&format!("<{tag}")).count()
            - lower.matches(&format!("</{tag}")).count();
        let close = lower.matches(&format!("</{tag}>")).count();
        let self_closing = lower.matches(&format!("<{tag}")).filter(|_| false).count();
        let _ = self_closing;
        if open > close {
            findings.push(format!("<{tag}> opened {open}× but closed {close}×"));
        }
    }
    if lower.contains("<img") && !lower.contains("alt=") {
        findings.push("<img> without alt attribute (accessibility)".into());
    }
    if lower.contains("onclick=") {
        findings.push("inline onclick handler (CSP-hostile; attach via script)".into());
    }
    // CSS declarations: inside { ... }, each declaration needs ':'.
    let mut rest = code;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            findings.push("unclosed CSS rule block '{'".into());
            break;
        };
        let body = &rest[open + 1..open + close];
        if body.contains('<') { break; } // not CSS
        for decl in body.split(';') {
            let d = decl.trim();
            if !d.is_empty() && !d.contains(':') && !d.contains('{') {
                findings.push(format!("CSS declaration without ':' — '{d}'"));
            }
        }
        rest = &rest[open + close + 1..];
    }
    findings
}

fn wat_static(code: &str) -> Vec<String> {
    let mut findings = Vec::new();
    let known = ["module", "func", "param", "result", "local", "export",
        "import", "memory", "table", "global", "type", "i32", "i64", "f32",
        "f64", "i32.add", "i32.sub", "i32.mul", "i32.div_s", "i32.const",
        "i64.add", "i64.const", "f64.add", "f64.const", "f32.const",
        "local.get", "local.set", "local.tee", "global.get", "global.set",
        "call", "return", "drop", "block", "loop", "if", "then", "else",
        "end", "br", "br_if", "unreachable", "nop", "i32.eq", "i32.lt_s",
        "i32.load", "i32.store", "memory.grow", "memory.size", "select",
        "i32.eqz", "i64.eqz", "f64.mul", "f64.div", "i32.rem_s", "data",
        "elem", "start", "mut", "v128"];
    for tok in code.split(|c: char| c.is_whitespace() || c == '(' || c == ')') {
        let t = tok.trim();
        if t.is_empty() || t.starts_with('$') || t.starts_with('"')
            || t.chars().all(|c| c.is_ascii_digit() || c == '-' || c == '.'
                || c == '+' || c == 'x' || c.is_ascii_hexdigit() && t.len() < 20
                && t.chars().next().is_some_and(|c| c.is_ascii_digit())) {
            continue;
        }
        if !known.contains(&t) && t.contains('.') {
            findings.push(format!("unknown WAT instruction/type '{t}'"));
            break;
        }
    }
    findings
}

// ------------------------------------------------- 2. type/shape checks
fn literal_kind(expr: &str) -> Option<&'static str> {
    let e = expr.trim().trim_end_matches([';', ',']);
    if (e.starts_with('"') && e.ends_with('"') && e.len() >= 2)
        || (e.starts_with('\'') && e.ends_with('\'') && e.len() > 2) {
        Some("string")
    } else if e == "true" || e == "false" || e == "True" || e == "False" {
        Some("bool")
    } else if e.parse::<i64>().is_ok() {
        Some("int")
    } else if e.parse::<f64>().is_ok() && e.chars().any(|c| c.is_ascii_digit()) {
        Some("float")
    } else if e.starts_with('[') && e.ends_with(']') {
        Some("list")
    } else if e == "null" || e == "None" || e == "nil" || e == "undefined" {
        Some("null")
    } else {
        None
    }
}
fn type_family(declared: &str) -> Option<&'static str> {
    let d = declared.trim().trim_end_matches("[]").trim_matches(|c| c == '<' || c == '>');
    Some(match d {
        "int" | "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16"
        | "u32" | "u64" | "u128" | "usize" | "long" | "short" | "byte"
        | "Int" | "Long" | "Short" | "Byte" | "Integer" | "number-int" => "int",
        "float" | "double" | "f32" | "f64" | "Float" | "Double" | "number"
        | "decimal" | "Decimal" => "float",
        "string" | "str" | "String" | "char*" | "char" | "Char" => "string",
        "bool" | "boolean" | "Bool" | "Boolean" => "bool",
        _ => return None,
    })
}
fn compatible(declared_family: &str, literal: &str) -> bool {
    declared_family == literal
        || (declared_family == "float" && literal == "int")
        || literal == "null"
}
fn check_types(code: &str, lang: Language, cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let mut findings: Vec<String> = Vec::new();
    for (ln, line) in code.lines().enumerate() {
        let t = line.trim();
        // `name: Type = literal` (TS, Rust let, Kotlin val, Swift let,
        // Python annotated assignment, PHP typed property-ish)
        if let Some((lhs, rhs)) = t.split_once('=') {
            if !lhs.contains("==") && !lhs.contains("!=")
                && !lhs.contains("<=") && !lhs.contains(">=") {
                if let Some((_, decl)) = lhs.rsplit_once(':') {
                    let decl = decl.trim().trim_end_matches('?');
                    if let (Some(fam), Some(lit)) =
                        (type_family(decl), literal_kind(rhs)) {
                        if !compatible(fam, lit) {
                            findings.push(format!(
                                "line {}: declared type '{decl}' ({fam}) assigned {lit} literal {}",
                                ln + 1, rhs.trim().trim_end_matches(';')));
                        }
                    }
                }
                // `Type name = literal` / `var name Type = literal` (Go)
                let lhs_clean = lhs.trim()
                    .trim_start_matches("var ").trim_start_matches("let ")
                    .trim_start_matches("const ").trim_start_matches("final ")
                    .trim_start_matches("public ").trim_start_matches("private ")
                    .trim_start_matches("static ");
                let words: Vec<&str> = lhs_clean.split_whitespace().collect();
                if words.len() == 2 {
                    // C-family: Type name ; Go: name Type
                    for (decl, _name) in [(words[0], words[1]), (words[1], words[0])] {
                        if let (Some(fam), Some(lit)) =
                            (type_family(decl), literal_kind(rhs)) {
                            if !compatible(fam, lit) {
                                findings.push(format!(
                                    "line {}: declared type '{decl}' ({fam}) assigned {lit} literal {}",
                                    ln + 1, rhs.trim().trim_end_matches(';')));
                            }
                            break;
                        }
                    }
                }
            }
        }
        // Return literal vs declared return type (Rust `-> T`, TS `): T`,
        // Python `-> T:`, Kotlin/Swift `-> T`/`): T`).
        if t.starts_with("return ") {
            if let Some(lit) = literal_kind(&t[7..]) {
                for marker in ["-> ", "): "] {
                    if let Some(pos) = code.find(marker) {
                        let decl: String = code[pos + marker.len()..]
                            .chars().take_while(|c| c.is_alphanumeric() || *c == '_')
                            .collect();
                        if let Some(fam) = type_family(&decl) {
                            if !compatible(fam, lit) {
                                findings.push(format!(
                                    "line {}: return {lit} literal but declared return type is '{decl}' ({fam})",
                                    ln + 1));
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
    // Call-site arity vs definition (all languages with a discovered fn).
    if let Some(sig) = discover_fn(code, lang) {
        for (ln, line) in code.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("def ") || t.starts_with("function ")
                || t.contains("fn ") && t.contains(&sig.name)
                || t.starts_with("func ") || t.starts_with("fun ") {
                continue;
            }
            let mut rest = line;
            while let Some(pos) = rest.find(&format!("{}(", sig.name)) {
                let before_ok = pos == 0 || !rest.as_bytes()[pos - 1]
                    .is_ascii_alphanumeric() && rest.as_bytes()[pos - 1] != b'_'
                    && rest.as_bytes()[pos - 1] != b'.';
                let args_start = pos + sig.name.len() + 1;
                if before_ok {
                    if let Some(close) = rest[args_start..].find(')') {
                        let args = &rest[args_start..args_start + close];
                        let argc = if args.trim().is_empty() { 0 }
                            else { args.matches(',').count() + 1 };
                        if argc != sig.params.len()
                            && !args.contains('(') {
                            findings.push(format!(
                                "line {}: call to {}() passes {argc} args, definition takes {}",
                                ln + 1, sig.name, sig.params.len()));
                        }
                    }
                }
                rest = &rest[args_start..];
            }
        }
    }
    // WAT result type vs const type.
    if lang == Language::Wat {
        if code.contains("(result i32)") && code.contains("f64.const") {
            findings.push("func declares (result i32) but pushes f64.const".into());
        }
        if code.contains("(result f64)") && code.contains("i32.const")
            && !code.contains("f64.convert") {
            findings.push("func declares (result f64) but pushes i32.const".into());
        }
        if code.contains("i32.add") && code.contains("f64.const") {
            findings.push("i32.add applied to f64.const operand".into());
        }
    }
    // SQL INSERT column/value count shape.
    if lang == Language::Sql {
        let upper = code.to_ascii_uppercase();
        if let Some(pos) = upper.find("INSERT INTO") {
            let stmt = &code[pos..];
            if let (Some(c1), Some(c2)) = (stmt.find('('), stmt.find(')')) {
                let cols = stmt[c1 + 1..c2].matches(',').count() + 1;
                if let Some(vpos) = stmt.to_ascii_uppercase().find("VALUES") {
                    if let (Some(v1), Some(v2)) =
                        (stmt[vpos..].find('('), stmt[vpos..].find(')')) {
                        let vals = stmt[vpos + v1 + 1..vpos + v2]
                            .matches(',').count() + 1;
                        if cols != vals {
                            findings.push(format!(
                                "INSERT lists {cols} columns but {vals} values"));
                        }
                    }
                }
            }
        }
    }
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    MechanismResult::new(Mechanism::TypeShape, status, cfg.cap(findings),
        format!("static-only: declared-type vs literal, return-type, and call-arity shape inference for {} (no compiler invoked)",
                lang.name()), started)
}

// ------------------------------------------------- 10. taint / security
fn check_taint(code: &str, lang: Language, cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let mut findings: Vec<String> = Vec::new();
    let lower = code.to_ascii_lowercase();
    // Secret leakage (all languages).
    for (ln, line) in code.lines().enumerate() {
        let l = line.to_ascii_lowercase();
        for key in ["api_key", "apikey", "api-key", "secret", "password",
                    "passwd", "access_token", "private_key", "auth_token"] {
            if l.contains(key) && (l.contains('=') || l.contains(':')) {
                if let Some((_, rhs)) = line.split_once(['=', ':']) {
                    let v = rhs.trim().trim_matches([',', ';']);
                    if (v.starts_with('"') || v.starts_with('\''))
                        && v.len() > 10
                        && !v.to_ascii_lowercase().contains("example")
                        && !v.to_ascii_lowercase().contains("placeholder")
                        && !v.contains("${") && !v.contains("env") {
                        findings.push(format!(
                            "line {}: hardcoded secret assigned to '{key}' (leakage if committed)",
                            ln + 1));
                    }
                }
                break;
            }
        }
        if line.contains("AKIA") && line.len() > 20 {
            findings.push(format!("line {}: AWS access key id pattern in source", ln + 1));
        }
        if line.contains("-----BEGIN") && line.contains("PRIVATE KEY") {
            findings.push(format!("line {}: embedded private key material", ln + 1));
        }
        if line.contains("ghp_") || line.contains("github_pat_") {
            findings.push(format!("line {}: GitHub token pattern in source", ln + 1));
        }
    }
    // Injection / unsafe APIs per language.
    let danger: &[(&str, &str)] = match lang {
        Language::JavaScript | Language::TypeScript => &[
            ("eval(", "eval() executes arbitrary strings (injection sink)"),
            ("new Function(", "new Function() is eval by another name"),
            ("innerHTML =", "innerHTML assignment is an XSS sink; use textContent"),
            ("innerHTML=", "innerHTML assignment is an XSS sink; use textContent"),
            ("document.write(", "document.write is an XSS sink"),
            ("child_process.exec(", "exec() with shell string is command-injection prone; use execFile"),
        ],
        Language::Python => &[
            ("eval(", "eval() executes arbitrary strings (injection sink)"),
            ("exec(", "exec() executes arbitrary strings (injection sink)"),
            ("os.system(", "os.system shell string is command-injection prone"),
            ("shell=True", "subprocess shell=True is command-injection prone"),
            ("pickle.loads", "pickle.loads on untrusted data is code execution"),
            ("yaml.load(", "yaml.load without SafeLoader constructs arbitrary objects"),
            ("__import__(", "dynamic __import__ of computed name"),
        ],
        Language::Php => &[
            ("eval(", "eval() executes arbitrary strings (injection sink)"),
            ("$_GET", "raw $_GET input used (validate/escape before sinks)"),
            ("$_POST", "raw $_POST input used (validate/escape before sinks)"),
            ("$_REQUEST", "raw $_REQUEST input used (validate/escape before sinks)"),
            ("shell_exec(", "shell_exec is command-injection prone"),
            ("unserialize(", "unserialize on untrusted data is object injection"),
        ],
        Language::Ruby => &[
            ("eval(", "eval() executes arbitrary strings (injection sink)"),
            ("system(", "system() shell string is command-injection prone"),
            ("Marshal.load", "Marshal.load on untrusted data is code execution"),
            ("params[", "raw params used (validate before sinks)"),
        ],
        Language::Lua => &[
            ("loadstring(", "loadstring compiles arbitrary strings (injection sink)"),
            ("os.execute(", "os.execute shell string is command-injection prone"),
            ("load(", "load() compiles arbitrary strings (injection sink)"),
        ],
        Language::Shell => &[
            ("eval ", "eval re-parses its arguments as shell code (injection sink)"),
            ("eval $", "eval of variable is command injection"),
        ],
        Language::Java | Language::Kotlin => &[
            ("Runtime.getRuntime().exec", "Runtime.exec shell string is command-injection prone"),
            ("ObjectInputStream", "Java deserialization of untrusted data is code execution"),
            ("ScriptEngine", "ScriptEngine eval is an injection sink"),
        ],
        Language::CSharp => &[
            ("Process.Start(", "Process.Start with computed args is command-injection prone"),
            ("BinaryFormatter", "BinaryFormatter deserialization is unsafe"),
        ],
        Language::Go => &[
            ("exec.Command(\"sh\"", "exec via sh -c is command-injection prone"),
            ("exec.Command(\"bash\"", "exec via bash -c is command-injection prone"),
        ],
        Language::Rust => &[
            ("Command::new(\"sh\")", "spawning sh -c is command-injection prone"),
            ("std::mem::transmute", "transmute bypasses type safety"),
        ],
        Language::C | Language::Cpp => &[
            ("system(", "system() shell string is command-injection prone"),
            ("popen(", "popen() shell string is command-injection prone"),
        ],
        Language::Swift => &[
            ("Process()", "Process launch with computed args is command-injection prone"),
        ],
        Language::Sql => &[],
        Language::HtmlCss => &[
            ("javascript:", "javascript: URL is an XSS sink"),
        ],
        Language::Wat => &[],
    };
    for (needle, msg) in danger {
        if let Some(ln) = line_of(code, needle) {
            // Lua load( also matches loadstring(; avoid double-count.
            if *needle == "load(" && code.contains("loadstring(") { continue; }
            findings.push(format!("line {ln}: {msg}"));
        }
    }
    // SQL string concatenation / interpolation into a query (all langs).
    let sql_concat = (lower.contains("select ") || lower.contains("insert into")
        || lower.contains("delete from") || lower.contains("update "))
        && (code.contains("\" +") || code.contains("' +") || code.contains("+ \"")
            || code.contains("${") || code.contains("f\"") || code.contains("f'")
            || code.contains(".format(") || code.contains("% (")
            || code.contains("||") && lang == Language::Sql);
    if sql_concat {
        findings.push(
            "SQL built by string concatenation/interpolation (injection); use bound parameters".into());
    }
    if lang == Language::Sql && (code.contains("' +") || code.contains("+ '")
        || code.contains("${")) {
        findings.push(
            "SQL text concatenates a value (injection shape); use ? placeholders".into());
    }
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    MechanismResult::new(Mechanism::TaintSecurity, status, cfg.cap(findings),
        format!("static-only: taint/unsafe-API/secret scan for {} (sink patterns; not a full dataflow analysis)",
                lang.name()), started)
}

// ------------------------------------------------- executable harness
struct ExecCtx {
    code: String,        // executable source (TS stripped when safe)
    lang: ExecLang,
    sig: Option<FnSig>,
    note: String,        // e.g. "typescript stripped to JS"
}
fn exec_ctx(code: &str, lang: Language) -> Option<ExecCtx> {
    match lang {
        Language::Python => Some(ExecCtx {
            sig: discover_fn(code, lang), code: code.to_string(),
            lang: ExecLang::Python, note: String::new(),
        }),
        Language::JavaScript => Some(ExecCtx {
            sig: discover_fn(code, lang), code: code.to_string(),
            lang: ExecLang::Node, note: String::new(),
        }),
        Language::TypeScript => strip_typescript(code).map(|js| ExecCtx {
            sig: discover_fn(&js, Language::JavaScript), code: js,
            lang: ExecLang::Node,
            note: "typescript types stripped (trivially-safe subset) and executed as JS".into(),
        }),
        _ => None,
    }
}
fn run_examples(ctx: &ExecCtx, examples: &[(String, String)], timeout_ms: u64)
    -> Result<Vec<serde_json::Value>, String> {
    // Evaluator holds lhs/rhs + expected values; worker only ever
    // receives {call name, args}. Forged candidate output is
    // drained as noise and never parsed.
    let job = serde_json::json!({
        "kind": "examples",
        "examples": examples.iter()
            .map(|(lhs, rhs)| serde_json::json!([lhs, rhs]))
            .collect::<Vec<_>>(),
    });
    match run_evaluator_job(&ctx.code, ctx.lang, job, timeout_ms) {
        Ok(serde_json::Value::Array(items)) => Ok(items),
        Ok(_) => Err("candidate crashed before tests completed: malformed evaluator result".into()),
        Err(f) if f.timed_out => Err(format!(
            "execution timed out after {timeout_ms}ms (contained)")),
        Err(f) if f.spawn_error => Err(f.message),
        Err(f) if f.flood => Err(f.message),
        Err(f) => Err(format!(
            "candidate crashed before tests completed: {}", f.stderr_tail())),
    }
}

/// Call harness: supervisor drives the worker directly, one
/// {call name, args} request per row. A hang is attributed to the
/// row whose reply never arrived before the deadline.
struct CallsOutcome {
    rows: Vec<serde_json::Value>,
    hang_row: Option<usize>,
    error: Option<String>,
}
fn run_calls(ctx: &ExecCtx, code_override: Option<&str>, rows: &[Vec<Value>],
             timeout_ms: u64) -> CallsOutcome {
    let code = code_override.unwrap_or(&ctx.code);
    let sig = ctx.sig.as_ref().expect("sig checked by caller");
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
    let mut worker = match spawn_worker(
        code, ctx.lang, serde_json::json!({}), deadline, timeout_ms)
    {
        Ok(w) => w,
        Err(f) => return CallsOutcome {
            rows: Vec::new(), hang_row: None,
            error: Some(if f.timed_out {
                format!("timed out after {timeout_ms}ms")
            } else if f.spawn_error || f.flood {
                f.message
            } else {
                format!("candidate crashed: {}", f.stderr_tail())
            }),
        },
    };
    let mut out_rows: Vec<serde_json::Value> = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let args = serde_json::Value::Array(
            row.iter().map(value_json).collect());
        match worker.call(&sig.name, &args, deadline, timeout_ms) {
            Ok((reply, _raw)) => {
                if reply["ok"] == serde_json::Value::Bool(true) {
                    out_rows.push(serde_json::json!({
                        "ok": true,
                        "v": reply["repr"].as_str().unwrap_or(""),
                    }));
                } else {
                    out_rows.push(serde_json::json!({
                        "ok": false,
                        "err": reply["err"].as_str().unwrap_or("candidate error"),
                    }));
                }
            }
            Err(f) => {
                let hang_row = if f.timed_out { Some(i) } else { None };
                worker.kill();
                return CallsOutcome {
                    rows: Vec::new(), hang_row,
                    error: Some(if f.timed_out {
                        format!("timed out after {timeout_ms}ms")
                    } else if f.flood {
                        f.message
                    } else {
                        format!("candidate crashed: {}", f.stderr_tail())
                    }),
                };
            }
        }
    }
    worker.shutdown();
    CallsOutcome { rows: out_rows, hang_row: None, error: None }
}

// ------------------------------------------------- 3. generated unit tests
/// Returns (result, spec_tests_ran_and_passed).
fn check_unit(ctx: Option<&ExecCtx>, lang: Language, spec: &Spec,
              cfg: &VerifyConfig) -> (MechanismResult, bool) {
    let started = Instant::now();
    let Some(ctx) = ctx else {
        return (MechanismResult::skipped(Mechanism::UnitTests, format!(
            "static-only language ({}): no execution claimed", lang.name())), false);
    };
    if !spec.examples.is_empty() {
        return match run_examples(ctx, &spec.examples, cfg.timeout_ms) {
            Ok(items) => {
                let mut findings = Vec::new();
                for ((lhs, rhs), item) in spec.examples.iter().zip(&items) {
                    if item["ok"] != serde_json::Value::Bool(true) {
                        findings.push(format!(
                            "example {lhs} == {rhs} failed: {}",
                            item["err"].as_str()
                                .map(|e| e.to_string())
                                .unwrap_or_else(|| format!(
                                    "got {}, want {}",
                                    item["got"].as_str().unwrap_or("?"),
                                    item["want"].as_str().unwrap_or("?")))));
                    }
                }
                let passed = findings.is_empty() && items.len() == spec.examples.len();
                (MechanismResult::new(Mechanism::UnitTests,
                    if passed { Status::Pass } else { Status::Fail },
                    cfg.cap(findings),
                    format!("execution-verified: {} spec examples executed in sandbox{}",
                            spec.examples.len(),
                            if ctx.note.is_empty() { String::new() }
                            else { format!(" ({})", ctx.note) }),
                    started), passed)
            }
            Err(e) => (MechanismResult::new(Mechanism::UnitTests, Status::Fail,
                vec![e], "execution-verified: spec examples attempted in sandbox".into(),
                started), false),
        };
    }
    // No spec: characterization smoke — top level must execute; the
    // discovered function is probed with several input shapes. Shape
    // rejections (TypeError/ValueError) are inconclusive, not failures.
    let probe_rows: Vec<Vec<Value>> = match &ctx.sig {
        Some(sig) if sig.params.len() <= 3 => {
            let mut rng = Rng::new(cfg.seed);
            let mut rows = sample_inputs(sig.params.len(), &mut rng, 4, false);
            rows.push((0..sig.params.len())
                .map(|_| Value::List(vec![1, 2, 3])).collect());
            rows.push((0..sig.params.len()).map(|_| Value::Int(2)).collect());
            rows
        }
        _ => Vec::new(),
    };
    if ctx.sig.is_some() && !probe_rows.is_empty() {
        let out = run_calls(ctx, None, &probe_rows, cfg.timeout_ms);
        if let Some(row) = out.hang_row {
            return (MechanismResult::new(Mechanism::UnitTests, Status::Fail,
                vec![format!("smoke call #{} hung (timeout contained)", row)],
                "execution-verified: characterization smoke".into(), started), false);
        }
        if let Some(e) = out.error {
            return (MechanismResult::new(Mechanism::UnitTests, Status::Fail,
                vec![e], "execution-verified: characterization smoke".into(),
                started), false);
        }
        let hard: Vec<String> = out.rows.iter().enumerate()
            .filter(|(_, r)| r["ok"] != serde_json::Value::Bool(true))
            .filter_map(|(i, r)| {
                let err = r["err"].as_str().unwrap_or("");
                let kind = err.split(':').next().unwrap_or("");
                if ["TypeError", "ValueError", "AttributeError"].contains(&kind) {
                    None
                } else {
                    Some(format!("smoke call #{} raised {err}", i))
                }
            }).collect();
        let ok_calls = out.rows.iter()
            .filter(|r| r["ok"] == serde_json::Value::Bool(true)).count();
        return (MechanismResult::new(Mechanism::UnitTests,
            if hard.is_empty() { Status::Pass } else { Status::Fail },
            cfg.cap(hard),
            format!("execution-verified: characterization smoke only (no spec examples; {ok_calls}/{} probe calls succeeded) — not a correctness proof{}",
                    out.rows.len(),
                    if ctx.note.is_empty() { String::new() }
                    else { format!("; {}", ctx.note) }),
            started), false);
    }
    // No function to probe: top-level load in the worker is the
    // smoke signal. Candidate output is noise, never a verdict.
    let deadline = Instant::now() + Duration::from_millis(cfg.timeout_ms.max(1));
    match spawn_worker(&ctx.code, ctx.lang, serde_json::json!({}),
                       deadline, cfg.timeout_ms) {
        Ok(worker) => {
            worker.shutdown();
            (MechanismResult::new(Mechanism::UnitTests, Status::Pass, Vec::new(),
                "execution-verified: characterization smoke only (no spec, no function discovered) — not a correctness proof".into(),
                started), false)
        }
        Err(f) => {
            let why = if f.timed_out {
                format!("top-level execution timed out after {}ms (contained)", cfg.timeout_ms)
            } else if f.spawn_error || f.flood {
                f.message.clone()
            } else {
                format!("top-level execution crashed: {}", f.stderr_tail())
            };
            (MechanismResult::new(Mechanism::UnitTests, Status::Fail,
                vec![why], "execution-verified: characterization smoke".into(),
                started), false)
        }
    }
}

// ------------------------------------------------- 4. property + shrinking
fn run_property(ctx: &ExecCtx, expr: &str, cases: &[(i64, i64)],
                timeout_ms: u64) -> Result<Vec<serde_json::Value>, String> {
    let job = serde_json::json!({
        "kind": "property",
        "expr": expr,
        "cases": cases.iter()
            .map(|(x, y)| serde_json::json!([x, y]))
            .collect::<Vec<_>>(),
    });
    match run_evaluator_job(&ctx.code, ctx.lang, job, timeout_ms) {
        Ok(serde_json::Value::Array(items)) => Ok(items),
        Ok(_) => Err("candidate crashed during property run: malformed evaluator result".into()),
        Err(f) if f.timed_out => Err(format!(
            "property run timed out after {timeout_ms}ms")),
        Err(f) if f.spawn_error || f.flood => Err(f.message),
        Err(f) => Err(format!(
            "candidate crashed during property run: {}", f.stderr_tail())),
    }
}
fn check_property(ctx: Option<&ExecCtx>, lang: Language, spec: &Spec,
                  cfg: &VerifyConfig) -> (MechanismResult, bool) {
    let started = Instant::now();
    let Some(expr) = &spec.property else {
        return (MechanismResult::skipped(Mechanism::PropertyTests,
            "no property declared in spec"), false);
    };
    let Some(ctx) = ctx else {
        return (MechanismResult::skipped(Mechanism::PropertyTests, format!(
            "static-only language ({}): property not executed", lang.name())), false);
    };
    let mut rng = Rng::new(cfg.seed ^ 0x9907);
    let n = cfg.property_cases.max(1);
    let cases: Vec<(i64, i64)> = (0..n)
        .map(|_| (rng.int_range(-50, 50), rng.int_range(-50, 50))).collect();
    match run_property(ctx, expr, &cases, cfg.timeout_ms) {
        Ok(bad) if bad.is_empty() => (MechanismResult::new(
            Mechanism::PropertyTests, Status::Pass, Vec::new(),
            format!("execution-verified: property '{expr}' held on {n} seeded cases (x,y in [-50,50])"),
            started), true),
        Ok(bad) => {
            // Shrink the first counterexample toward (0,0).
            let first = &bad[0];
            let mut cur = (first["x"].as_i64().unwrap_or(0),
                           first["y"].as_i64().unwrap_or(0));
            let mut err = first["err"].as_str().unwrap_or("").to_string();
            for _ in 0..10 {
                let (x, y) = cur;
                let mut cands = vec![(0, y), (x, 0), (x / 2, y), (x, y / 2),
                                     (x / 2, y / 2),
                                     (x - x.signum(), y), (x, y - y.signum()),
                                     (0, 0)];
                cands.retain(|c| *c != cur
                    && c.0.abs() + c.1.abs() < x.abs() + y.abs());
                cands.sort_by_key(|c| c.0.abs() + c.1.abs());
                cands.dedup();
                if cands.is_empty() { break; }
                match run_property(ctx, expr, &cands, cfg.timeout_ms) {
                    Ok(still_bad) if !still_bad.is_empty() => {
                        let b = &still_bad[0];
                        cur = (b["x"].as_i64().unwrap_or(cur.0),
                               b["y"].as_i64().unwrap_or(cur.1));
                        err = b["err"].as_str().unwrap_or("").to_string();
                    }
                    _ => break,
                }
            }
            (MechanismResult::new(Mechanism::PropertyTests, Status::Fail,
                vec![format!(
                    "property '{expr}' violated; minimal counterexample x={}, y={} ({err}); {} of {n} cases failed",
                    cur.0, cur.1, bad.len())],
                "execution-verified: property testing with shrinking".into(),
                started), false)
        }
        Err(e) => (MechanismResult::new(Mechanism::PropertyTests, Status::Fail,
            vec![e], "execution-verified: property testing attempted".into(),
            started), false),
    }
}

// ------------------------------------------------- 5. fuzzing
fn check_fuzz(ctx: Option<&ExecCtx>, lang: Language,
              cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let Some(ctx) = ctx else {
        return MechanismResult::skipped(Mechanism::Fuzzing, format!(
            "static-only language ({}): no execution claimed", lang.name()));
    };
    let Some(sig) = &ctx.sig else {
        return MechanismResult::skipped(Mechanism::Fuzzing,
            "no function discovered to fuzz");
    };
    if cfg.max_fuzz_cases == 0 {
        return MechanismResult::skipped(Mechanism::Fuzzing,
            "disabled by budget (max_fuzz_cases=0)");
    }
    let mut rng = Rng::new(cfg.seed ^ 0xf022);
    // Boundary corpus first (0/±1/small ints are where crashes and
    // hangs live), then seeded random/edge values.
    let boundary = [0i64, 1, -1, 2, 3, 7, 10, -10];
    let rows: Vec<Vec<Value>> = (0..cfg.max_fuzz_cases)
        .map(|i| {
            if i < boundary.len() {
                vec![Value::Int(boundary[i]); sig.params.len()]
            } else {
                (0..sig.params.len())
                    .map(|_| gen_value(&mut rng, i % 3 == 0)).collect()
            }
        })
        .collect();
    let out = run_calls(ctx, None, &rows, cfg.timeout_ms.max(1_000));
    if let Some(row) = out.hang_row {
        let input = rows.get(row).map(|r| r.iter().map(|v| v.describe())
            .collect::<Vec<_>>().join(", ")).unwrap_or_default();
        return MechanismResult::new(Mechanism::Fuzzing, Status::Fail,
            vec![format!("fuzz case #{row} hung on {}({input}) (timeout contained)",
                         sig.name)],
            "execution-verified: bounded seeded fuzzing with hang capture".into(),
            started);
    }
    if let Some(e) = out.error {
        return MechanismResult::new(Mechanism::Fuzzing, Status::Fail, vec![e],
            "execution-verified: bounded seeded fuzzing".into(), started);
    }
    // Unexpected crash classes = findings; validation-style
    // rejections (TypeError/ValueError) are handled input refusal.
    let unexpected = ["ZeroDivisionError", "IndexError", "KeyError",
        "RecursionError", "MemoryError", "OverflowError", "ReferenceError",
        "RangeError", "NameError", "UnboundLocalError"];
    let mut findings = Vec::new();
    let mut rejected = 0usize;
    for (i, r) in out.rows.iter().enumerate() {
        if r["ok"] == serde_json::Value::Bool(true) { continue; }
        let err = r["err"].as_str().unwrap_or("");
        let kind = err.split(':').next().unwrap_or("");
        if unexpected.contains(&kind) {
            let input = rows[i].iter().map(|v| v.describe())
                .collect::<Vec<_>>().join(", ");
            findings.push(format!(
                "fuzz crash: {}({input}) raised {err}", sig.name));
            if findings.len() >= 8 { break; }
        } else {
            rejected += 1;
        }
    }
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    MechanismResult::new(Mechanism::Fuzzing, status, cfg.cap(findings),
        format!("execution-verified: {} seeded fuzz cases (seed {:#x}); {rejected} handled rejections (TypeError/ValueError class), unexpected-crash classes are findings",
                rows.len(), cfg.seed), started)
}

// ------------------------------------------------- 6. differential
fn check_differential(ctx: Option<&ExecCtx>, lang: Language,
                      reference: Option<&str>, cfg: &VerifyConfig)
    -> (MechanismResult, bool) {
    let started = Instant::now();
    let Some(reference) = reference else {
        return (MechanismResult::skipped(Mechanism::Differential,
            "no reference implementation supplied"), false);
    };
    let Some(ctx) = ctx else {
        return (MechanismResult::skipped(Mechanism::Differential, format!(
            "static-only language ({}): differential execution not claimed",
            lang.name())), false);
    };
    let Some(sig) = &ctx.sig else {
        return (MechanismResult::skipped(Mechanism::Differential,
            "no function discovered in candidate"), false);
    };
    let mut rng = Rng::new(cfg.seed ^ 0xd1ff);
    let rows: Vec<Vec<Value>> = (0..48)
        .map(|_| (0..sig.params.len())
            .map(|_| Value::Int(rng.int_range(-30, 30))).collect())
        .collect();
    // Candidate and reference in separate worker processes;
    // supervisor compares reprs. Neither sees the other's code.
    let deadline = Instant::now()
        + Duration::from_millis(cfg.timeout_ms.max(1));
    let spawn_both = |deadline: Instant| -> Result<
        (HarnessSession, HarnessSession), JobFailure> {
        let cand = spawn_worker(&ctx.code, ctx.lang,
                                serde_json::json!({}), deadline,
                                cfg.timeout_ms)?;
        match spawn_worker(reference, ctx.lang, serde_json::json!({}),
                           deadline, cfg.timeout_ms) {
            Ok(r) => Ok((cand, r)),
            Err(f) => {
                cand.kill();
                Err(f)
            }
        }
    };
    let outcome: Result<Vec<serde_json::Value>, JobFailure> =
        (|| {
            let (mut cand, mut refr) = spawn_both(deadline)?;
            let mut bad: Vec<serde_json::Value> = Vec::new();
            let mut failure: Option<JobFailure> = None;
            for (i, row) in rows.iter().enumerate() {
                let args = serde_json::Value::Array(
                    row.iter().map(value_json).collect());
                let a = match cand.call(&sig.name, &args, deadline,
                                        cfg.timeout_ms) {
                    Ok((reply, _)) => {
                        if reply["ok"] == serde_json::Value::Bool(true) {
                            reply["repr"].as_str().unwrap_or("").to_string()
                        } else {
                            format!("ERR:{}",
                                    reply["kind"].as_str().unwrap_or("Error"))
                        }
                    }
                    Err(f) => { failure = Some(f); break; }
                };
                let b = match refr.call(&sig.name, &args, deadline,
                                        cfg.timeout_ms) {
                    Ok((reply, _)) => {
                        if reply["ok"] == serde_json::Value::Bool(true) {
                            reply["repr"].as_str().unwrap_or("").to_string()
                        } else {
                            format!("ERR:{}",
                                    reply["kind"].as_str().unwrap_or("Error"))
                        }
                    }
                    Err(f) => { failure = Some(f); break; }
                };
                if a != b {
                    bad.push(serde_json::json!({
                        "i": i, "cand": a, "ref": b,
                    }));
                }
            }
            match failure {
                Some(f) => {
                    cand.kill();
                    refr.kill();
                    Err(f)
                }
                None => {
                    cand.shutdown();
                    refr.shutdown();
                    Ok(bad)
                }
            }
        })();
    match outcome {
        Err(f) if f.timed_out => (MechanismResult::new(
            Mechanism::Differential, Status::Fail,
            vec![format!("differential run timed out after {}ms", cfg.timeout_ms)],
            "execution-verified: differential testing".into(), started), false),
        Ok(bad) if bad.is_empty() => (
            MechanismResult::new(Mechanism::Differential, Status::Pass, Vec::new(),
                format!("execution-verified: candidate matches reference on {} seeded inputs",
                        rows.len()), started), true),
        Ok(bad) => {
            let findings = bad.iter().take(8).map(|b| {
                let i = b["i"].as_u64().unwrap_or(0) as usize;
                let input = rows.get(i).map(|r| r.iter().map(|v| v.describe())
                    .collect::<Vec<_>>().join(", ")).unwrap_or_default();
                format!("divergence on {}({input}): candidate={}, reference={}",
                        sig.name, b["cand"].as_str().unwrap_or("?"),
                        b["ref"].as_str().unwrap_or("?"))
            }).collect();
            (MechanismResult::new(Mechanism::Differential, Status::Fail,
                cfg.cap(findings),
                format!("execution-verified: {} of {} inputs diverged from reference",
                        bad.len(), rows.len()), started), false)
        }
        Err(f) => (MechanismResult::new(Mechanism::Differential, Status::Fail,
            vec![format!("differential harness crashed: {}", f.stderr_tail())],
            "execution-verified: differential testing attempted".into(),
            started), false),
    }
}

// ------------------------------------------------- 7. mutation testing
fn mutants(code: &str, limit: usize, seed: u64) -> Vec<(String, String)> {
    let swaps: &[(&str, &str)] = &[
        (" + ", " - "), (" - ", " + "), (" * ", " + "), (" / ", " * "),
        (" // ", " * "), (" < ", " > "), (" > ", " < "), (" <= ", " < "),
        (" >= ", " > "), (" == ", " != "), (" != ", " == "),
        (" && ", " || "), (" || ", " && "), (" and ", " or "),
        (" or ", " and "),
    ];
    let mut all: Vec<(String, String)> = Vec::new();
    for line in code.lines() {
        let t = line.trim();
        if t.starts_with("//") || t.starts_with('#') { continue; }
        for (from, to) in swaps {
            if let Some(pos) = line.find(from) {
                // Skip matches inside string literals on this line.
                let before = &line[..pos];
                if before.matches('"').count() % 2 == 1
                    || before.matches('\'').count() % 2 == 1 {
                    continue;
                }
                let offset = code.find(line).unwrap_or(0);
                let mut mutant = code.to_string();
                mutant.replace_range(offset + pos..offset + pos + from.len(), to);
                all.push((format!("'{from}' -> '{to}' in: {t}"), mutant));
            }
        }
        // Constant tweak: return <int> -> return <int+1>
        if let Some(rest) = t.strip_prefix("return ") {
            if let Ok(n) = rest.trim_end_matches(';').parse::<i64>() {
                let offset = code.find(line).unwrap_or(0);
                let mut mutant = code.to_string();
                let needle = format!("return {n}");
                if let Some(pos) = line.find(&needle) {
                    mutant.replace_range(
                        offset + pos..offset + pos + needle.len(),
                        &format!("return {}", n + 1));
                    all.push((format!("return {n} -> return {}", n + 1), mutant));
                }
            }
        }
    }
    if all.len() > limit && limit > 0 {
        // Deterministic even sampling across the mutant list.
        let mut rng = Rng::new(seed ^ 0x9a7a);
        let start = rng.below(all.len() as u64) as usize;
        let step = all.len() as f64 / limit as f64;
        let picked: Vec<_> = (0..limit)
            .map(|i| all[(start + (i as f64 * step) as usize) % all.len()].clone())
            .collect();
        return picked;
    }
    all
}
fn check_mutation(ctx: Option<&ExecCtx>, lang: Language, spec: &Spec,
                  cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let Some(ctx) = ctx else {
        return MechanismResult::skipped(Mechanism::Mutation, format!(
            "static-only language ({}): mutants not executed", lang.name()));
    };
    if cfg.mutation_limit == 0 {
        return MechanismResult::skipped(Mechanism::Mutation,
            "disabled by budget (mutation_limit=0)");
    }
    let muts = mutants(&ctx.code, cfg.mutation_limit, cfg.seed);
    if muts.is_empty() {
        return MechanismResult::skipped(Mechanism::Mutation,
            "no mutable operators/constants found");
    }
    let timeout = cfg.timeout_ms.min(1_000);
    // Oracle: spec examples if present, else characterization outputs
    // on fixed seeded inputs (kill = output changes).
    let char_rows: Vec<Vec<Value>> = match &ctx.sig {
        Some(sig) => {
            let mut rng = Rng::new(cfg.seed ^ 0xc4a2);
            (0..12).map(|_| (0..sig.params.len())
                .map(|_| Value::Int(rng.int_range(-15, 15))).collect()).collect()
        }
        None => Vec::new(),
    };
    let baseline: Option<Vec<serde_json::Value>> = if spec.examples.is_empty()
        && !char_rows.is_empty() {
        let out = run_calls(ctx, None, &char_rows, timeout);
        if out.error.is_some() || out.hang_row.is_some() { None }
        else { Some(out.rows) }
    } else { None };
    if spec.examples.is_empty() && baseline.is_none() {
        return MechanismResult::skipped(Mechanism::Mutation,
            "no spec examples and characterization baseline unavailable");
    }
    let mut killed = 0usize;
    let mut survived: Vec<String> = Vec::new();
    for (desc, mutant) in &muts {
        let dead = if !spec.examples.is_empty() {
            let mctx = ExecCtx { code: mutant.clone(), lang: ctx.lang,
                                 sig: ctx.sig.clone(), note: String::new() };
            match run_examples(&mctx, &spec.examples, timeout) {
                Ok(items) => items.iter().any(|i|
                    i["ok"] != serde_json::Value::Bool(true)),
                Err(_) => true, // mutant crashes/hangs: killed
            }
        } else {
            let out = run_calls(ctx, Some(mutant), &char_rows, timeout);
            if out.error.is_some() || out.hang_row.is_some() {
                true
            } else {
                let base = baseline.as_ref().unwrap();
                out.rows.iter().zip(base.iter()).any(|(a, b)| a != b)
            }
        };
        if dead { killed += 1; } else { survived.push(desc.clone()); }
    }
    let rate = killed as f64 / muts.len() as f64;
    let oracle = if spec.examples.is_empty() {
        "characterization inputs"
    } else { "spec examples" };
    let findings = if rate < 0.5 {
        vec![format!(
            "weak tests: mutation kill rate {rate:.2} ({killed}/{} killed via {oracle}); surviving mutants: {}",
            muts.len(), survived.iter().take(4).cloned()
                .collect::<Vec<_>>().join("; "))]
    } else { Vec::new() };
    let mut result = MechanismResult::new(Mechanism::Mutation,
        if rate >= 0.5 { Status::Pass } else { Status::Fail },
        cfg.cap(findings),
        format!("execution-verified: {killed}/{} mutants killed via {oracle} (kill rate {rate:.2})",
                muts.len()), started);
    result.score = Some(rate);
    result
}

// ------------------------------------------------- 8. contracts
fn contract_identifiers(expr: &str) -> Vec<String> {
    expr.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty()
            && w.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_'))
        .map(|w| w.to_string())
        .collect()
}
fn check_contract(ctx: Option<&ExecCtx>, code: &str, lang: Language,
                  spec: &Spec, cfg: &VerifyConfig)
    -> (MechanismResult, bool) {
    let started = Instant::now();
    if spec.pre.is_none() && spec.post.is_none() && spec.invariant.is_none() {
        return (MechanismResult::skipped(Mechanism::Contract,
            "no pre/post/invariant contract declared (spec or code comments)"),
            false);
    }
    let mut findings: Vec<String> = Vec::new();
    let sig = discover_fn(code, lang);
    let params: Vec<String> = sig.as_ref().map(|s| s.params.clone())
        .unwrap_or_default();
    let keywords = ["true", "false", "True", "False", "and", "or", "not",
                    "null", "None", "nil", "abs", "min", "max", "len"];
    for (kind, expr) in [("pre", &spec.pre), ("post", &spec.post),
                         ("invariant", &spec.invariant)] {
        let Some(expr) = expr else { continue };
        let norm = expr.replace(' ', "");
        if ["true", "True", "1==1", "1===1"].contains(&norm.as_str()) {
            findings.push(format!("{kind} contract '{expr}' is a tautology (checks nothing)"));
        }
        for id in contract_identifiers(expr) {
            if !params.contains(&id) && id != "result"
                && !keywords.contains(&id.as_str())
                && sig.as_ref().is_none_or(|s| s.name != id) {
                findings.push(format!(
                    "{kind} contract references unknown identifier '{id}' (params: {})",
                    params.join(", ")));
            }
        }
    }
    let Some(ctx) = ctx else {
        let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
        return (MechanismResult::new(Mechanism::Contract, status,
            cfg.cap(findings),
            format!("static-only: contract well-formedness for {} (identifiers resolve, no tautology); not executed",
                    lang.name()), started), false);
    };
    let Some(sig) = &ctx.sig else {
        return (MechanismResult::skipped(Mechanism::Contract,
            "contract declared but no function discovered to bind it to"), false);
    };
    if !findings.is_empty() {
        return (MechanismResult::new(Mechanism::Contract, Status::Fail,
            cfg.cap(findings),
            "static-only: contract malformed, not executed".into(), started),
            false);
    }
    let mut rng = Rng::new(cfg.seed ^ 0xc047);
    let rows: Vec<Vec<Value>> = (0..40)
        .map(|_| (0..sig.params.len())
            .map(|_| Value::Int(rng.int_range(-30, 30))).collect())
        .collect();
    let pre = spec.pre.as_deref().unwrap_or(match ctx.lang {
        ExecLang::Python => "True", ExecLang::Node => "true" });
    let post = spec.post.as_deref().unwrap_or(match ctx.lang {
        ExecLang::Python => "True", ExecLang::Node => "true" });
    let invariant = spec.invariant.as_deref().unwrap_or(match ctx.lang {
        ExecLang::Python => "True", ExecLang::Node => "true" });
    // Evaluator holds pre/post/invariant; worker only receives
    // {call name, args} for rows satisfying pre.
    let job = serde_json::json!({
        "kind": "contract",
        "name": sig.name,
        "params": sig.params,
        "pre": pre,
        "post": post,
        "invariant": invariant,
        "rows": rows.iter().map(|row| serde_json::json!({
            "args": row.iter().map(value_json).collect::<Vec<_>>(),
            "args_str": row.iter().map(|v| v.describe())
                .collect::<Vec<_>>().join(","),
        })).collect::<Vec<_>>(),
    });
    match run_evaluator_job(&ctx.code, ctx.lang, job, cfg.timeout_ms) {
        Err(f) if f.timed_out => (MechanismResult::new(
            Mechanism::Contract, Status::Fail,
            vec![format!("contract run timed out after {}ms", cfg.timeout_ms)],
            "execution-verified: contract checking".into(), started), false),
        Ok(payload) => {
            let bad = payload["bad"].as_array().cloned().unwrap_or_default();
            let checked = payload["checked"].as_u64().unwrap_or(0);
            if checked == 0 {
                return (MechanismResult::new(Mechanism::Contract, Status::Fail,
                    vec!["precondition never satisfied by generated inputs; contract vacuous".into()],
                    "execution-verified: contract checking (0 inputs passed pre)".into(),
                    started), false);
            }
            let findings: Vec<String> = bad.iter().take(8).map(|b| format!(
                "{} contract violated on {}({}): result={}",
                b["kind"].as_str().unwrap_or("?"), sig.name,
                b["args"].as_str().unwrap_or("?"),
                b["result"].as_str().unwrap_or("?"))).collect();
            let passed = bad.is_empty();
            (MechanismResult::new(Mechanism::Contract,
                if passed { Status::Pass } else { Status::Fail },
                cfg.cap(findings),
                format!("execution-verified: pre/post/invariant checked on {checked} inputs satisfying pre"),
                started), passed)
        }
        Err(f) => (MechanismResult::new(Mechanism::Contract, Status::Fail,
            vec![format!("contract harness crashed: {}", f.stderr_tail())],
            "execution-verified: contract checking attempted".into(), started),
            false),
    }
}

// ------------------------------------------------- 9. symbolic / bounded SMT-style
/// Tiny expression evaluator for bounded constraint solving over
/// small integer domains (brute force = the honest SMT substitute at
/// this scale; bounds are always stated in evidence).
struct ExprEval<'a> {
    chars: Vec<char>,
    pos: usize,
    vars: &'a std::collections::HashMap<String, f64>,
    div_zero: bool,
}
impl<'a> ExprEval<'a> {
    fn peek(&self) -> Option<char> { self.chars.get(self.pos).copied() }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() { self.pos += 1; }
        c
    }
    fn skip_ws(&mut self) {
        while self.peek().is_some_and(|c| c == ' ') { self.pos += 1; }
    }
    fn eat(&mut self, s: &str) -> bool {
        self.skip_ws();
        let rest: String = self.chars[self.pos..].iter().collect();
        if rest.starts_with(s) {
            // Word operators need a boundary.
            let after = rest[s.len()..].chars().next();
            if s.chars().all(|c| c.is_alphabetic())
                && after.is_some_and(|c| c.is_alphanumeric() || c == '_') {
                return false;
            }
            self.pos += s.len();
            true
        } else { false }
    }
    fn parse(&mut self) -> Option<f64> {
        let v = self.parse_or()?;
        self.skip_ws();
        if self.pos == self.chars.len() { Some(v) } else { None }
    }
    fn parse_or(&mut self) -> Option<f64> {
        let mut v = self.parse_and()?;
        loop {
            if self.eat("||") || self.eat("or") {
                let r = self.parse_and()?;
                v = if v != 0.0 || r != 0.0 { 1.0 } else { 0.0 };
            } else { return Some(v); }
        }
    }
    fn parse_and(&mut self) -> Option<f64> {
        let mut v = self.parse_cmp()?;
        loop {
            if self.eat("&&") || self.eat("and") {
                let r = self.parse_cmp()?;
                v = if v != 0.0 && r != 0.0 { 1.0 } else { 0.0 };
            } else { return Some(v); }
        }
    }
    fn parse_cmp(&mut self) -> Option<f64> {
        let v = self.parse_add()?;
        for (op, f) in [("==", (|a: f64, b: f64| a == b) as fn(f64, f64) -> bool),
                        ("!=", |a, b| a != b), ("<=", |a, b| a <= b),
                        (">=", |a, b| a >= b), ("<", |a, b| a < b),
                        (">", |a, b| a > b)] {
            if self.eat(op) {
                let r = self.parse_add()?;
                return Some(if f(v, r) { 1.0 } else { 0.0 });
            }
        }
        Some(v)
    }
    fn parse_add(&mut self) -> Option<f64> {
        let mut v = self.parse_mul()?;
        loop {
            if self.eat("+") { v += self.parse_mul()?; }
            else if self.eat("-") { v -= self.parse_mul()?; }
            else { return Some(v); }
        }
    }
    fn parse_mul(&mut self) -> Option<f64> {
        let mut v = self.parse_pow()?;
        loop {
            if self.eat("//") {
                let r = self.parse_pow()?;
                if r == 0.0 { self.div_zero = true; return Some(0.0); }
                v = (v / r).floor();
            } else if self.eat("*") {
                v *= self.parse_pow()?;
            } else if self.eat("/") {
                let r = self.parse_pow()?;
                if r == 0.0 { self.div_zero = true; return Some(0.0); }
                v /= r;
            } else if self.eat("%") {
                let r = self.parse_pow()?;
                if r == 0.0 { self.div_zero = true; return Some(0.0); }
                v %= r;
            } else { return Some(v); }
        }
    }
    fn parse_pow(&mut self) -> Option<f64> {
        let v = self.parse_unary()?;
        if self.eat("**") || self.eat("^") {
            let r = self.parse_pow()?;
            Some(v.powf(r))
        } else { Some(v) }
    }
    fn parse_unary(&mut self) -> Option<f64> {
        if self.eat("-") { return Some(-self.parse_unary()?); }
        if self.eat("!") || self.eat("not") {
            return Some(if self.parse_unary()? == 0.0 { 1.0 } else { 0.0 });
        }
        self.parse_atom()
    }
    fn parse_atom(&mut self) -> Option<f64> {
        self.skip_ws();
        match self.peek()? {
            '(' => {
                self.bump();
                let v = self.parse_or()?;
                self.skip_ws();
                if self.bump() == Some(')') { Some(v) } else { None }
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = self.pos;
                while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '.') {
                    self.pos += 1;
                }
                self.chars[start..self.pos].iter().collect::<String>()
                    .parse::<f64>().ok()
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = self.pos;
                while self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
                    self.pos += 1;
                }
                let name: String = self.chars[start..self.pos].iter().collect();
                match name.as_str() {
                    "true" | "True" => Some(1.0),
                    "false" | "False" => Some(0.0),
                    "abs" | "min" | "max" => {
                        self.skip_ws();
                        if self.bump() != Some('(') { return None; }
                        let a = self.parse_or()?;
                        let v = if self.eat(",") {
                            let b = self.parse_or()?;
                            match name.as_str() {
                                "min" => a.min(b),
                                "max" => a.max(b),
                                _ => return None,
                            }
                        } else if name == "abs" { a.abs() } else { return None };
                        self.skip_ws();
                        if self.bump() == Some(')') { Some(v) } else { None }
                    }
                    _ => self.vars.get(&name).copied(),
                }
            }
            _ => None,
        }
    }
}
fn eval_expr(expr: &str, vars: &std::collections::HashMap<String, f64>)
    -> Option<(f64, bool)> {
    let mut ev = ExprEval {
        chars: expr.chars().collect(), pos: 0, vars, div_zero: false,
    };
    ev.parse().map(|v| (v, ev.div_zero))
}
fn extract_return_expr(code: &str, lang: Language) -> Option<String> {
    let stripped = strip_strings_comments(code, lang);
    for line in stripped.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("return ") {
            let expr = rest.trim().trim_end_matches(';').trim();
            if !expr.is_empty() && !expr.contains('[') && !expr.contains('"')
                && !expr.contains('\'') && !expr.contains('.')
                    || expr.contains(".abs()") {
                return Some(expr.replace(".abs()", "")
                    .replace("Math.abs", "abs").replace('$', ""));
            }
            if !expr.is_empty() && !expr.contains('[') {
                // Method calls etc: unsupported, keep looking.
                continue;
            }
        }
    }
    None
}
fn check_symbolic(code: &str, lang: Language, spec: &Spec,
                  cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let Some(expr) = extract_return_expr(code, lang) else {
        return MechanismResult::skipped(Mechanism::Symbolic,
            "no simple arithmetic return expression to solve over");
    };
    let mut vars: Vec<String> = contract_identifiers(&expr).into_iter()
        .filter(|id| !["abs", "min", "max", "true", "false", "True", "False"]
            .contains(&id.as_str()))
        .collect();
    vars.sort();
    vars.dedup();
    if vars.len() > 4 {
        return MechanismResult::skipped(Mechanism::Symbolic, format!(
            "return expression has {} variables; bounded domain cap is 4",
            vars.len()));
    }
    // Domain: [-8,8]^n, shrunk so combinations stay bounded.
    let half: i64 = match vars.len() { 0 | 1 | 2 => 8, 3 => 5, _ => 3 };
    let width = (2 * half + 1) as usize;
    let combos = width.pow(vars.len() as u32);
    let constraint = spec.symbolic.clone().or_else(|| spec.post.clone());
    let mut findings: Vec<String> = Vec::new();
    let mut checked = 0usize;
    'outer: for idx in 0..combos {
        let mut map = std::collections::HashMap::new();
        let mut rem = idx;
        for v in &vars {
            map.insert(v.clone(), (rem % width) as f64 - half as f64);
            rem /= width;
        }
        let Some((result, div_zero)) = eval_expr(&expr, &map) else {
            return MechanismResult::skipped(Mechanism::Symbolic, format!(
                "return expression '{expr}' outside supported arithmetic subset"));
        };
        checked += 1;
        let assignment = vars.iter()
            .map(|v| format!("{v}={}", map[v] as i64))
            .collect::<Vec<_>>().join(", ");
        if div_zero {
            findings.push(format!(
                "division/modulo by zero reachable: return {expr} with {assignment}"));
            break 'outer;
        }
        if !result.is_finite() || result.abs() > 1e15 {
            findings.push(format!(
                "result overflow/non-finite: return {expr} = {result} with {assignment}"));
            break 'outer;
        }
        if let Some(constraint) = &constraint {
            let mut cmap = map.clone();
            cmap.insert("result".into(), result);
            if let Some((holds, _)) = eval_expr(constraint, &cmap) {
                if holds == 0.0 {
                    findings.push(format!(
                        "counterexample to '{constraint}': {assignment} gives result={result}"));
                    break 'outer;
                }
            }
        }
    }
    // Cross-check the evaluator against crate::calc_symbolic for the
    // single-variable case (same engine family as calculator grounding).
    let mut cross = String::new();
    if vars.len() == 1 && findings.is_empty() {
        let renamed = expr.replace(&vars[0], "x");
        if let Ok(v) = crate::calc_symbolic::eval_symbolic_at(&renamed, 2.0) {
            let mut map = std::collections::HashMap::new();
            map.insert(vars[0].clone(), 2.0);
            if let Some((mine, false)) = eval_expr(&expr, &map) {
                cross = format!(
                    "; evaluator cross-checked vs calc_symbolic at {}=2 ({mine} vs {v})",
                    vars[0]);
            }
        }
    }
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    MechanismResult::new(Mechanism::Symbolic, status, cfg.cap(findings),
        format!("static-only: bounded constraint solving over return '{expr}', domain [{},{}]^{} = {checked} combinations{}; bounded proof only, not full verification{}",
                -half, half, vars.len(),
                constraint.as_ref().map(|c| format!(", constraint '{c}'"))
                    .unwrap_or_default(),
                cross),
        started)
}

// ------------------------------------------------- 11. complexity
fn loop_nesting(code: &str, lang: Language) -> usize {
    let stripped = strip_strings_comments(code, lang);
    let mut max_depth = 0usize;
    let mut brace_depth = 0i64;
    let mut loop_brace_depths: Vec<i64> = Vec::new();
    let mut loop_indents: Vec<usize> = Vec::new();
    for line in stripped.lines() {
        let t = line.trim();
        let is_loop = contains_word(t, "for") || contains_word(t, "while")
            || t.starts_with("loop ") || t == "loop {"
            || (lang == Language::Ruby && t.ends_with(" do"));
        if matches!(lang, Language::Python | Language::Ruby | Language::Lua
                    | Language::Shell) {
            if is_loop {
                // Nesting = stack of strictly increasing loop indents
                // (a loop inside a def is depth 1, not 2).
                let indent = line.len() - line.trim_start().len();
                while loop_indents.last().is_some_and(|d| *d >= indent) {
                    loop_indents.pop();
                }
                loop_indents.push(indent);
                max_depth = max_depth.max(loop_indents.len());
            }
        } else {
            loop_brace_depths.retain(|d| brace_depth >= *d);
            if is_loop {
                max_depth = max_depth.max(loop_brace_depths.len() + 1);
                loop_brace_depths.push(brace_depth + 1);
            }
            brace_depth += line.matches('{').count() as i64
                - line.matches('}').count() as i64;
        }
    }
    max_depth
}
fn declared_exponent(spec: &Spec) -> Option<f64> {
    let c = spec.complexity.as_ref()?.replace(' ', "").to_ascii_lowercase();
    Some(if c.contains("2^n") || c.contains("n!") { 99.0 }
        else if c.contains("n^3") || c.contains("n³") { 3.0 }
        else if c.contains("n^2") || c.contains("n²") { 2.0 }
        else if c.contains("nlogn") { 1.2 }
        else if c.contains("logn") { 0.2 }
        else if c.contains("(n)") { 1.0 }
        else if c.contains("(1)") { 0.0 }
        else { return None })
}
fn check_complexity(ctx: Option<&ExecCtx>, code: &str, lang: Language,
                    spec: &Spec, cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let nesting = loop_nesting(code, lang);
    let recursive = discover_fn(code, lang).is_some_and(|sig| {
        code.matches(&format!("{}(", sig.name)).count() > 1
            && code.lines().filter(|l| l.contains(&format!("{}(", sig.name)))
                .count() > 1
    });
    let mut findings = Vec::new();
    let mut evidence = format!(
        "static-only: loop-nesting estimate O(n^{nesting}){}",
        if recursive { ", recursive (check base case / memoization)" } else { "" });
    let mut score = Some(nesting as f64);
    // Measured scaling where executable (full budgets only; the
    // finalize path sets max_fuzz_cases=0 and stays static here).
    if let Some(ctx) = ctx {
        if cfg.max_fuzz_cases > 0 {
            if let Some(sig) = &ctx.sig {
                if sig.params.len() == 1 {
                    if let Some((exponent, times, kind)) =
                        measure_scaling(ctx, sig, cfg) {
                        evidence = format!(
                            "execution-verified: measured scaling exponent {exponent:.2} over n=300..2400 ({kind} input, per-call ms {times:?}); static loop-nesting estimate O(n^{nesting})");
                        score = Some(exponent);
                        if let Some(declared) = declared_exponent(spec) {
                            if exponent > declared + 0.75 {
                                findings.push(format!(
                                    "measured complexity exponent {exponent:.2} exceeds declared {} (exponent {declared})",
                                    spec.complexity.as_deref().unwrap_or("")));
                            }
                        }
                    }
                }
            }
        }
    }
    if findings.is_empty() {
        if let Some(declared) = declared_exponent(spec) {
            if (nesting as f64) > declared + 0.6 && score == Some(nesting as f64) {
                findings.push(format!(
                    "static loop nesting O(n^{nesting}) exceeds declared {}",
                    spec.complexity.as_deref().unwrap_or("")));
            }
        }
    }
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    let mut result = MechanismResult::new(Mechanism::Complexity, status,
        cfg.cap(findings), evidence, started);
    result.score = score;
    result
}
fn measure_scaling(ctx: &ExecCtx, sig: &FnSig, cfg: &VerifyConfig)
    -> Option<(f64, Vec<f64>, &'static str)> {
    let sizes = [300usize, 600, 1200, 2400];
    let timeout_ms = cfg.timeout_ms.max(5_000);
    for kind in ["list", "int"] {
        // Warmup + per-size min-of-trials inside the worker (extra
        // trials skipped when a single call is already slow) to
        // keep timing noise and IPC overhead out of the measure.
        // Times are worker-reported; a candidate can lie about
        // timing, so this remains a complexity estimate, and the
        // static loop-nesting estimate is reported alongside.
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut worker = match spawn_worker(
            &ctx.code, ctx.lang, serde_json::json!({}), deadline,
            timeout_ms)
        {
            Ok(w) => w,
            Err(_) => continue,
        };
        let req = serde_json::json!({
            "op": "scale", "name": sig.name,
            "sizes": sizes, "kind": kind,
        });
        let reply = worker.request(&req.to_string(), deadline, timeout_ms);
        let times: Option<Vec<f64>> = match reply {
            Ok((reply, _)) if reply["ok"] == serde_json::Value::Bool(true) => {
                reply["times"].as_array().map(|items| {
                    items.iter().filter_map(|v| v.as_f64()).collect()
                })
            }
            _ => None,
        };
        match times {
            Some(times) if times.len() == sizes.len()
                && times.iter().all(|t| *t > 0.0) =>
            {
                worker.shutdown();
                // Log-log least-squares slope over all sizes (more
                // robust than endpoint ratio under timing noise).
                let xs: Vec<f64> = sizes.iter().map(|n| (*n as f64).ln()).collect();
                let ys: Vec<f64> = times.iter().map(|t| t.ln()).collect();
                let mx = xs.iter().sum::<f64>() / xs.len() as f64;
                let my = ys.iter().sum::<f64>() / ys.len() as f64;
                let num: f64 = xs.iter().zip(&ys)
                    .map(|(x, y)| (x - mx) * (y - my)).sum();
                let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
                let exponent = if den > 0.0 { num / den } else { 0.0 };
                let rounded: Vec<f64> = times.iter()
                    .map(|t| (t * 1000.0).round() / 1000.0).collect();
                return Some((exponent, rounded, kind));
            }
            _ => worker.kill(),
        }
    }
    None
}

// ------------------------------------------------- 12. coverage + replay
fn check_coverage_replay(ctx: Option<&ExecCtx>, code: &str, lang: Language,
                         spec: &Spec, prior: &[MechanismResult],
                         cfg: &VerifyConfig) -> MechanismResult {
    let started = Instant::now();
    let mut findings = Vec::new();
    let mut evidence_parts: Vec<String> = Vec::new();
    let mut score = None;
    // Line coverage (Python settrace; JS/static honest estimates).
    if let Some(ctx) = ctx {
        if ctx.lang == ExecLang::Python && cfg.max_fuzz_cases > 0 {
            if let Some(frac) = python_coverage(ctx, spec, cfg) {
                score = Some(frac);
                evidence_parts.push(format!(
                    "execution-verified: line coverage {:.0}% of candidate lines under generated tests",
                    frac * 100.0));
            }
        }
    }
    if score.is_none() {
        let total = code.lines().filter(|l| !l.trim().is_empty()).count().max(1);
        let unreachable = prior.iter()
            .find(|r| r.mechanism == Mechanism::StaticAnalysis)
            .map(|r| r.findings.iter()
                .filter(|f| f.contains("unreachable")).count())
            .unwrap_or(0);
        let frac = 1.0 - unreachable as f64 / total as f64;
        score = Some(frac);
        evidence_parts.push(format!(
            "static-only: reachable-line estimate {:.0}% ({unreachable} unreachable of {total} lines); no line-coverage instrumentation for {}",
            frac * 100.0, lang.name()));
    }
    // Regression canary: re-run spec examples, must reproduce.
    if let Some(ctx) = ctx {
        if !spec.examples.is_empty() {
            match run_examples(ctx, &spec.examples, cfg.timeout_ms) {
                Ok(items) => {
                    let ok = items.iter().all(|i|
                        i["ok"] == serde_json::Value::Bool(true));
                    evidence_parts.push(format!(
                        "regression canary: {} spec examples re-run, {}",
                        spec.examples.len(),
                        if ok { "all reproduce" } else { "DIVERGED" }));
                    if !ok {
                        findings.push("regression canary diverged on re-run (nondeterminism?)".into());
                    }
                }
                Err(e) => findings.push(format!("regression canary failed: {e}")),
            }
        }
    }
    // Deterministic replay proof trace over prior results.
    let trace = proof_trace(code, lang, cfg.seed, prior);
    let trace2 = proof_trace(code, lang, cfg.seed, prior);
    if trace != trace2 {
        findings.push("replay proof trace is nondeterministic".into());
    }
    evidence_parts.push(format!(
        "deterministic replay proof trace {trace} (code+language+seed+mechanism outcomes, latencies excluded)"));
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    let mut result = MechanismResult::new(Mechanism::CoverageReplay, status,
        cfg.cap(findings), evidence_parts.join("; "), started);
    result.score = score;
    result
}
fn proof_trace(code: &str, lang: Language, seed: u64,
               results: &[MechanismResult]) -> String {
    let mut parts: Vec<Vec<u8>> = vec![
        code.as_bytes().to_vec(),
        lang.name().as_bytes().to_vec(),
        seed.to_le_bytes().to_vec(),
    ];
    for r in results {
        parts.push(format!("{}:{}:{}", r.mechanism.name(), r.status.name(),
                           r.findings.join("|")).into_bytes());
    }
    let refs: Vec<&[u8]> = parts.iter().map(|p| p.as_slice()).collect();
    fnv_hex(&refs)
}
fn python_coverage(ctx: &ExecCtx, spec: &Spec, cfg: &VerifyConfig)
    -> Option<f64> {
    // Coverage instrumentation must run in the candidate process;
    // the worker shim execs the candidate under settrace and
    // reports hit/total. Counts are worker-reported (a candidate
    // tampering with settrace can inflate them), so coverage is
    // evidence, never a verification gate by itself.
    let extra = if !spec.examples.is_empty() {
        serde_json::json!({
            "mode": "coverage",
            "calls": spec.examples.iter().map(|(lhs, _)| lhs.clone())
                .collect::<Vec<_>>(),
        })
    } else if let Some(sig) = &ctx.sig {
        serde_json::json!({
            "mode": "coverage",
            "calls": [],
            "fn": {
                "name": sig.name,
                "args": vec![serde_json::json!(2); sig.params.len()],
            },
        })
    } else {
        serde_json::json!({"mode": "coverage", "calls": []})
    };
    let deadline = Instant::now()
        + Duration::from_millis(cfg.timeout_ms.max(1));
    let worker = spawn_worker(&ctx.code, ExecLang::Python, extra,
                              deadline, cfg.timeout_ms).ok()?;
    let payload = worker.ready_extra["coverage"].clone();
    worker.shutdown();
    let hit = payload["hit"].as_f64()?;
    let total = payload["total"].as_f64()?;
    if total > 0.0 { Some((hit / total).min(1.0)) } else { None }
}

// ------------------------------------------------- license / dependency audit
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LicenseClass { Permissive, Copyleft, Unknown }
fn classify_license(s: &str) -> LicenseClass {
    let l = s.to_ascii_lowercase();
    if l.contains("agpl") || l.contains("gpl") || l.contains("lgpl")
        || l.contains("mpl") || l.contains("epl") || l.contains("cddl")
        || l.contains("eupl") || l.contains("copyleft") {
        // Dual-licensed "MIT OR Apache-2.0" style stays permissive;
        // anything mentioning GPL-family is flagged copyleft.
        if (l.contains("mit") || l.contains("apache")) && l.contains(" or ")
            && !l.contains("gpl") {
            return LicenseClass::Permissive;
        }
        return LicenseClass::Copyleft;
    }
    if ["mit", "apache", "bsd", "isc", "unlicense", "zlib", "cc0",
        "python-2.0", "psf", "boost", "ofl", "wtfpl"]
        .iter().any(|k| l.contains(k)) {
        LicenseClass::Permissive
    } else {
        LicenseClass::Unknown
    }
}
fn inline_license(line: &str) -> Option<String> {
    let lower = line.to_ascii_lowercase();
    for key in ["license:", "license =", "license="] {
        if let Some(pos) = lower.find(key) {
            let rest = line[pos + key.len()..].trim()
                .trim_matches(|c: char| c == '"' || c == '\'' || c == ','
                    || c == '}' || c == ' ');
            let v: String = rest.chars()
                .take_while(|c| c.is_alphanumeric() || "-.+ ".contains(*c))
                .collect();
            let v = v.trim().to_string();
            if !v.is_empty() { return Some(v); }
        }
    }
    None
}
/// Audit a dependency manifest's text. Supported: Cargo.toml,
/// package.json, requirements.txt, go.mod, Gemfile, composer.json,
/// pom.xml, build.gradle(.kts). Honest bound: most manifests carry
/// no per-dependency license metadata, so unannotated dependencies
/// are flagged unknown/missing rather than assumed permissive.
/// Annotate with `license: MIT` on the dependency line (or the
/// manifest's native license field) to clear a flag. Copyleft is a
/// policy flag (Stanley's permissive-license preference), not a
/// correctness failure — evidence says so.
pub fn audit_manifest(name: &str, text: &str) -> MechanismResult {
    let started = Instant::now();
    let cfg = VerifyConfig::default();
    let lower_name = name.to_ascii_lowercase();
    let mut deps: Vec<(String, Option<String>)> = Vec::new();
    let mut package_license: Option<String> = None;
    if lower_name.contains("cargo") || text.contains("[dependencies]") {
        let mut in_deps = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with('[') {
                in_deps = t.contains("dependencies");
                continue;
            }
            if t.starts_with("license") && !in_deps {
                package_license = inline_license(t).or(package_license);
            }
            if in_deps && t.contains('=') && !t.starts_with('#') {
                let dep = t.split('=').next().unwrap_or("").trim()
                    .trim_matches('"').to_string();
                if !dep.is_empty() {
                    deps.push((dep, inline_license(t)));
                }
            }
        }
    } else if lower_name.contains("package.json")
        || (text.trim_start().starts_with('{') && text.contains("\"dependencies\"")
            && !lower_name.contains("composer")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(text) {
            package_license = v["license"].as_str().map(|s| s.to_string());
            for section in ["dependencies", "devDependencies"] {
                if let Some(obj) = v[section].as_object() {
                    for dep in obj.keys() {
                        deps.push((dep.clone(), None));
                    }
                }
            }
        }
    } else if lower_name.contains("composer") {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(text) {
            package_license = v["license"].as_str().map(|s| s.to_string())
                .or_else(|| v["license"].as_array()
                    .and_then(|a| a.first())
                    .and_then(|x| x.as_str()).map(|s| s.to_string()));
            for section in ["require", "require-dev"] {
                if let Some(obj) = v[section].as_object() {
                    for dep in obj.keys() {
                        if dep != "php" && !dep.starts_with("ext-") {
                            deps.push((dep.clone(), None));
                        }
                    }
                }
            }
        }
    } else if lower_name.contains("requirements") {
        for line in text.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') && !t.contains("license") {
                continue;
            }
            let dep: String = t.chars()
                .take_while(|c| c.is_alphanumeric() || "-_".contains(*c))
                .collect();
            if !dep.is_empty() {
                deps.push((dep, inline_license(t)));
            }
        }
    } else if lower_name.contains("go.mod") || text.starts_with("module ") {
        let mut in_require = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with("require (") { in_require = true; continue; }
            if in_require && t == ")" { in_require = false; continue; }
            let body = t.strip_prefix("require ").unwrap_or(t);
            if (in_require || t.starts_with("require "))
                && body.contains('/') {
                let dep = body.split_whitespace().next().unwrap_or("")
                    .to_string();
                if !dep.is_empty() {
                    deps.push((dep, inline_license(t)));
                }
            }
        }
    } else if lower_name.contains("gemfile") || text.contains("gem '")
        || text.contains("gem \"") {
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("gem ") {
                let dep = rest.trim_matches(|c: char| c == '\'' || c == '"'
                    || c == ' ' || c == ',')
                    .split(['\'', '"', ',']).next().unwrap_or("").to_string();
                if !dep.is_empty() {
                    deps.push((dep, inline_license(t)));
                }
            }
        }
    } else if lower_name.contains("pom") || text.contains("<project") {
        if let Some(pos) = text.find("<licenses>") {
            let section = &text[pos..];
            if let Some(npos) = section.find("<name>") {
                if let Some(end) = section[npos..].find("</name>") {
                    package_license = Some(
                        section[npos + 6..npos + end].trim().to_string());
                }
            }
        }
        let mut rest = text;
        while let Some(pos) = rest.find("<artifactId>") {
            let after = &rest[pos + 12..];
            if let Some(end) = after.find("</artifactId>") {
                let dep = after[..end].trim().to_string();
                if !dep.is_empty() { deps.push((dep, None)); }
                rest = &after[end..];
            } else { break; }
        }
        // First artifactId is usually the project itself.
        if deps.len() > 1 { deps.remove(0); }
    } else if lower_name.contains("gradle") {
        for line in text.lines() {
            let t = line.trim();
            for kw in ["implementation", "api", "compileOnly", "runtimeOnly",
                       "testImplementation"] {
                if t.starts_with(kw) && (t.contains('\'') || t.contains('"')) {
                    let dep = t.split(['\'', '"']).nth(1).unwrap_or("")
                        .to_string();
                    if !dep.is_empty() {
                        deps.push((dep, inline_license(t)));
                    }
                }
            }
        }
    }
    let mut findings = Vec::new();
    let mut permissive = 0usize;
    if let Some(lic) = &package_license {
        match classify_license(lic) {
            LicenseClass::Permissive => permissive += 1,
            LicenseClass::Copyleft => findings.push(format!(
                "package license '{lic}' is copyleft (policy flag: permissive preferred)")),
            LicenseClass::Unknown => findings.push(format!(
                "package license '{lic}' is unknown/unrecognized")),
        }
    }
    for (dep, lic) in &deps {
        match lic {
            Some(lic) => match classify_license(lic) {
                LicenseClass::Permissive => permissive += 1,
                LicenseClass::Copyleft => findings.push(format!(
                    "dependency '{dep}' license '{lic}' is copyleft (policy flag)")),
                LicenseClass::Unknown => findings.push(format!(
                    "dependency '{dep}' license '{lic}' is unknown/unrecognized")),
            },
            None => findings.push(format!(
                "dependency '{dep}': license missing/unknown in manifest (not assumed permissive)")),
        }
    }
    if deps.is_empty() && package_license.is_none() {
        findings.push(format!(
            "no dependencies or license metadata found in {name} (unrecognized or empty manifest)"));
    }
    let total = deps.len() + usize::from(package_license.is_some());
    let status = if findings.is_empty() { Status::Pass } else { Status::Fail };
    let mut result = MechanismResult::new(Mechanism::LicenseAudit, status,
        cfg.cap(findings),
        format!("static-only: license audit of {name}: {} dependencies, package license {}, {permissive}/{total} known-permissive; manifest text parse only (no registry lookup)",
                deps.len(),
                package_license.as_deref().unwrap_or("missing")),
        started);
    result.score = Some(if total > 0 {
        permissive as f64 / total as f64
    } else { 0.0 });
    result
}
fn manifest_name(code: &str, hint: Option<&str>) -> Option<String> {
    if let Some(h) = hint {
        let hl = h.to_ascii_lowercase();
        for name in ["cargo.toml", "package.json", "requirements.txt",
                     "go.mod", "gemfile", "composer.json", "pom.xml",
                     "build.gradle"] {
            if hl.contains(name) { return Some(name.to_string()); }
        }
    }
    let t = code.trim_start();
    if code.contains("[dependencies]") || code.contains("[package]") {
        Some("Cargo.toml".into())
    } else if t.starts_with('{') && code.contains("\"dependencies\"") {
        Some("package.json".into())
    } else if t.starts_with("module ") && code.contains("require") {
        Some("go.mod".into())
    } else if code.contains("<project") && code.contains("<artifactId>") {
        Some("pom.xml".into())
    } else if code.lines().any(|l| l.trim_start().starts_with("gem '")) {
        Some("Gemfile".into())
    } else {
        None
    }
}

// ------------------------------------------------- orchestration
/// Verify `code` with all enabled mechanisms. `language_hint` is a
/// fence tag / extension / manifest name. `spec` follows the DSL in
/// the module docs; `reference` is a same-language reference
/// implementation for differential testing.
pub fn verify_code(code: &str, language_hint: Option<&str>,
                   spec: Option<&str>, reference: Option<&str>,
                   cfg: &VerifyConfig) -> CodeVerificationReport {
    let language = detect_language(code, language_hint);
    let mut results: Vec<MechanismResult> = Vec::new();
    if code.len() > cfg.max_code_bytes {
        results.push(MechanismResult {
            mechanism: Mechanism::StaticAnalysis, status: Status::Fail,
            findings: vec![format!(
                "code is {} bytes, over the {}-byte verification cap (low-RAM bound); not verified",
                code.len(), cfg.max_code_bytes)],
            evidence: "static-only: size cap".into(),
            latency_ms: 0, score: None,
        });
        return finish_report(language, code, cfg, results, false, true);
    }
    // Manifest input: license audit only, everything else honestly
    // skipped (running code mechanisms on a manifest is nonsense).
    if let Some(name) = manifest_name(code, language_hint) {
        if cfg.enabled(Mechanism::LicenseAudit) {
            results.push(audit_manifest(&name, code));
        }
        for m in Mechanism::ALL {
            if m != Mechanism::LicenseAudit && cfg.enabled(m) {
                results.push(MechanismResult::skipped(m,
                    "manifest input: license audit only"));
            }
        }
        let license_ok = results.iter()
            .find(|r| r.mechanism == Mechanism::LicenseAudit)
            .is_some_and(|r| r.status.is_pass());
        return finish_report(language, code, cfg, results, false, !license_ok);
    }
    let parsed_spec = parse_spec(spec, code);
    let ctx = exec_ctx(code, language);
    let mut execution_verified = false;
    let mut run = |m: Mechanism, f: &mut dyn FnMut() -> (MechanismResult, bool)| {
        if cfg.enabled(m) {
            let (result, exec_pass) = f();
            if exec_pass { execution_verified = true; }
            results.push(result);
        }
    };
    run(Mechanism::StaticAnalysis,
        &mut || (check_static(code, language, cfg), false));
    run(Mechanism::TypeShape,
        &mut || (check_types(code, language, cfg), false));
    run(Mechanism::UnitTests,
        &mut || check_unit(ctx.as_ref(), language, &parsed_spec, cfg));
    run(Mechanism::PropertyTests,
        &mut || check_property(ctx.as_ref(), language, &parsed_spec, cfg));
    run(Mechanism::Fuzzing,
        &mut || (check_fuzz(ctx.as_ref(), language, cfg), false));
    run(Mechanism::Differential,
        &mut || check_differential(ctx.as_ref(), language, reference, cfg));
    run(Mechanism::Mutation,
        &mut || (check_mutation(ctx.as_ref(), language, &parsed_spec, cfg), false));
    run(Mechanism::Contract,
        &mut || check_contract(ctx.as_ref(), code, language, &parsed_spec, cfg));
    run(Mechanism::Symbolic,
        &mut || (check_symbolic(code, language, &parsed_spec, cfg), false));
    run(Mechanism::TaintSecurity,
        &mut || (check_taint(code, language, cfg), false));
    run(Mechanism::Complexity,
        &mut || (check_complexity(ctx.as_ref(), code, language, &parsed_spec, cfg), false));
    if cfg.enabled(Mechanism::CoverageReplay) {
        let prior = results.clone();
        results.push(check_coverage_replay(
            ctx.as_ref(), code, language, &parsed_spec, &prior, cfg));
    }
    if cfg.enabled(Mechanism::LicenseAudit) {
        results.push(MechanismResult::skipped(Mechanism::LicenseAudit,
            "not a dependency manifest (use audit_manifest)"));
    }
    // Required checks: static, type, taint always; unit when a spec
    // was supplied. Failure or skip of a required check = UNVERIFIED.
    let required_failed = [Mechanism::StaticAnalysis, Mechanism::TypeShape,
                           Mechanism::TaintSecurity]
        .iter().any(|m| cfg.enabled(*m) && results.iter()
            .find(|r| r.mechanism == *m)
            .is_none_or(|r| !r.status.is_pass()))
        || (spec.is_some() && cfg.enabled(Mechanism::UnitTests)
            && results.iter().find(|r| r.mechanism == Mechanism::UnitTests)
                .is_none_or(|r| !r.status.is_pass()));
    let any_failed = results.iter().any(|r| r.status.is_fail());
    finish_report(language, code, cfg, results, execution_verified,
                  required_failed || any_failed)
}
fn finish_report(language: Language, code: &str, cfg: &VerifyConfig,
                 results: Vec<MechanismResult>, execution_verified: bool,
                 unverified: bool) -> CodeVerificationReport {
    let label = if unverified {
        "UNVERIFIED".to_string()
    } else if execution_verified {
        "verified-by-execution".to_string()
    } else {
        "static-checked".to_string()
    };
    let proof_hash = proof_trace(code, language, cfg.seed, &results);
    let resident_bytes = code.len()
        + results.iter().map(|r| r.evidence.len()
            + r.findings.iter().map(|f| f.len() + 24).sum::<usize>()
            + 96).sum::<usize>()
        + 256;
    CodeVerificationReport {
        language, execution_verified: execution_verified && !unverified,
        label, results, proof_hash, resident_bytes,
        code_bytes: code.len(),
    }
}

// ------------------------------------------------------------------ tests
#[cfg(test)]
mod tests {
    use super::*;

    fn fast_cfg() -> VerifyConfig {
        VerifyConfig {
            max_fuzz_cases: 32, property_cases: 32, mutation_limit: 6,
            timeout_ms: 1_500, ..VerifyConfig::default()
        }
    }
    /// (language, buggy snippet, clean snippet) for all 18 adapters.
    fn fixtures() -> Vec<(Language, &'static str, &'static str)> {
        vec![
            (Language::JavaScript,
             "var x = eval(userInput);\nconsole.log(x);",
             "function add(a, b) {\n  return a + b;\n}"),
            (Language::TypeScript,
             "const count: number = \"hello\";\nfunction add(a: number, b: number): number {\n  return a + b;\n}",
             "function add(a: number, b: number): number {\n  return a + b;\n}"),
            (Language::Python,
             "def collect(x, acc=[]):\n    acc.append(x)\n    return acc",
             "def add(a: int, b: int) -> int:\n    return a + b"),
            (Language::Rust,
             "fn get(x: Option<i32>) -> i32 {\n    return x.unwrap();\n}",
             "fn add(a: i32, b: i32) -> i32 {\n    return a + b;\n}"),
            (Language::C,
             "#include <stdio.h>\nint main(void) {\n    char buf[16];\n    gets(buf);\n    return 0;\n}",
             "int add(int a, int b) {\n    return a + b;\n}"),
            (Language::Cpp,
             "#include <cstring>\nvoid copy(char* dst, const char* src) {\n    strcpy(dst, src);\n}",
             "int add(int a, int b) {\n    return a + b;\n}"),
            (Language::Java,
             "class Main {\n    int count = \"hello\";\n    int add(int a, int b) {\n        return a + b;\n    }\n}",
             "class Main {\n    int add(int a, int b) {\n        return a + b;\n    }\n}"),
            (Language::Kotlin,
             "fun add(a: Int, b: Int): Int {\n    val count: Int = \"hello\"\n    return a + b\n}",
             "fun add(a: Int, b: Int): Int {\n    return a + b\n}"),
            (Language::CSharp,
             "class Main {\n    int count = \"hello\";\n    int Add(int a, int b) {\n        return a + b;\n    }\n}",
             "class Main {\n    int Add(int a, int b) {\n        return a + b;\n    }\n}"),
            (Language::Go,
             "package main\n\nfunc add(a int, b int) int {\n    var count int = \"hello\"\n    _ = count\n    return a + b\n}",
             "package main\n\nfunc add(a int, b int) int {\n    return a + b\n}"),
            (Language::Php,
             "<?php\nfunction run($code) {\n    eval($_GET['x']);\n}",
             "<?php\nfunction add($a, $b) {\n    return $a + $b;\n}"),
            (Language::Ruby,
             "def run(code)\n  eval(params[:x])\nend",
             "def add(a, b)\n  return a + b\nend"),
            (Language::Swift,
             "func add(a: Int, b: Int) -> Int {\n    let count: Int = \"hello\"\n    return a + b\n}",
             "func add(a: Int, b: Int) -> Int {\n    return a + b\n}"),
            (Language::Lua,
             "local function run(code)\n  return loadstring(code)()\nend",
             "local function add(a, b)\n  return a + b\nend"),
            (Language::Sql,
             "DELETE FROM users;",
             "SELECT id, name FROM users WHERE id = ?;"),
            (Language::HtmlCss,
             "<div class=\"box\">\n  <p>Hello</p>\n  <img src=\"x.png\">\n",
             "<div class=\"box\">\n  <p>Hello</p>\n  <img src=\"x.png\" alt=\"x\">\n</div>"),
            (Language::Shell,
             "#!/bin/bash\nDIR=$1\nrm -rf $DIR/build",
             "#!/bin/bash\nset -euo pipefail\nname=\"$1\"\necho \"hello $name\""),
            (Language::Wat,
             "(module (func (result i32) f64.const 1.5))",
             "(module (func (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))"),
        ]
    }

    #[test]
    fn per_language_buggy_caught_clean_passes() {
        assert_eq!(fixtures().len(), 18);
        let cfg = fast_cfg();
        let mut false_positives = 0;
        for (lang, buggy, clean) in fixtures() {
            let t0 = Instant::now();
            let bad = verify_code(buggy, Some(lang.name()), None, None, &cfg);
            let caught: Vec<&str> = bad.results.iter()
                .filter(|r| r.status.is_fail())
                .map(|r| r.mechanism.name()).collect();
            assert!(!caught.is_empty(),
                "{}: seeded bug NOT caught: {}", lang.name(), bad.summary());
            assert_eq!(bad.label, "UNVERIFIED", "{}", lang.name());
            let good = verify_code(clean, Some(lang.name()), None, None, &cfg);
            let fp: Vec<String> = good.results.iter()
                .filter(|r| r.status.is_fail())
                .map(|r| format!("{}: {:?}", r.mechanism.name(), r.findings))
                .collect();
            if !fp.is_empty() { false_positives += 1; }
            assert!(fp.is_empty(),
                "{}: clean snippet false positives: {fp:?}", lang.name());
            assert_ne!(good.label, "UNVERIFIED", "{}", lang.name());
            // Execution honesty: only py/js/ts may claim execution.
            if !matches!(lang, Language::Python | Language::JavaScript
                         | Language::TypeScript) {
                assert!(!good.execution_verified, "{}", lang.name());
                assert_eq!(good.label, "static-checked", "{}", lang.name());
            }
            eprintln!("{:12} buggy caught by {:?} | clean {} | {}ms",
                      lang.name(), caught, good.label,
                      t0.elapsed().as_millis());
        }
        eprintln!("per-language: 18/18 buggy caught, false positives {false_positives}/18");
        assert_eq!(false_positives, 0);
    }

    #[test]
    fn language_detection_hints_and_heuristics() {
        assert_eq!(detect_language("", Some("ts")), Language::TypeScript);
        assert_eq!(detect_language("", Some("c++")), Language::Cpp);
        assert_eq!(detect_language("", Some("bash")), Language::Shell);
        assert_eq!(detect_language("def f(x):\n    return x + 1", None),
                   Language::Python);
        assert_eq!(detect_language("(module (func))", None), Language::Wat);
        assert_eq!(detect_language("<?php echo 1;", None), Language::Php);
        assert_eq!(detect_language("<html><body>x</body></html>", None),
                   Language::HtmlCss);
        let blocks = extract_code_blocks(
            "text\n```python\ndef f():\n    return 1\n```\nmid\n```\nplain\n```\n");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].0.as_deref(), Some("python"));
        assert_eq!(blocks[1].0, None);
    }

    #[test]
    fn unfenced_code_like_draft_is_a_block_prose_is_not() {
        // Code-only answers are unfenced; they must still verify.
        let draft = "def add(a, b):\n    return a + b";
        let blocks = draft_code_blocks(draft);
        assert_eq!(blocks.len(), 1);
        assert!(!blocks[0].fenced);
        assert_eq!(&draft[blocks[0].start..blocks[0].end], draft);
        // Short prose intro + unfenced code region.
        let draft2 = "Here is the function:\ndef add(a, b):\n    return a + b";
        let blocks = draft_code_blocks(draft2);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].code.starts_with("def add"));
        // Prose, incl. prose mentioning code, is not a code block.
        assert!(draft_code_blocks("Plain prose answer here.").is_empty());
        assert!(draft_code_blocks(
            "The function returns the sum of its two arguments. \
             It is written in Python and handles integers.").is_empty());
        assert!(draft_code_blocks("42").is_empty());
        // Fenced blocks keep body spans for repair replacement.
        let draft3 = "Try:\n```python\ndef f():\n    return 1\n```\nDone.";
        let blocks = draft_code_blocks(draft3);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].fenced);
        assert_eq!(&draft3[blocks[0].start..blocks[0].end], "def f():\n    return 1\n");
    }

    #[test]
    fn repair_candidates_fix_static_defects_and_reverify() {
        let cfg = VerifyConfig::bounded();
        let buggy = "def collect(x, acc=[]):\n    acc.append(x)\n    return acc";
        assert_eq!(verify_code(buggy, Some("python"), None, None, &cfg).label, "UNVERIFIED");
        let cands = repair_candidates(buggy, Language::Python);
        assert!(cands.iter().any(|(n, _)| n == "mutable-default-to-none"), "{cands:?}");
        let (_, fixed) = cands.iter()
            .find(|(n, _)| n == "mutable-default-to-none").unwrap();
        assert!(fixed.contains("acc=None") && fixed.contains("if acc is None:"));
        // Selection rule: only a candidate that re-verifies passes.
        let report = verify_code(fixed, Some("python"),
            Some("collect(1) == [1]\ncollect(2) == [2]"), None, &cfg);
        assert!(report.passed(), "{}", report.summary());
        // Bare except + missing colon + unclosed bracket repairs.
        let cands = repair_candidates(
            "def f(x)\n    try:\n        return int(x)\n    except:\n        return 0",
            Language::Python);
        assert!(cands.iter().any(|(n, _)| n == "bare-except-to-exception"));
        assert!(cands.iter().any(|(n, _)| n == "missing-block-colon"));
        let cands = repair_candidates("def f(x):\n    return (x + 1", Language::Python);
        assert!(cands.iter().any(|(n, c)| n == "close-unclosed-brackets" && c.trim_end().ends_with(')')));
        // Clean code yields no candidates; spec extraction is assert-only.
        assert!(repair_candidates("def add(a, b):\n    return a + b", Language::Python).is_empty());
        assert_eq!(
            spec_from_query("Write it.\nIt must pass: assert add(2, 3)==5\nassert add(0, 0) == 0").as_deref(),
            Some("add(2, 3)==5\nadd(0, 0) == 0"));
        assert_eq!(spec_from_query("write add"), None);
    }

    #[test]
    fn unit_examples_execution_verified_and_failure_unverified() {
        let cfg = fast_cfg();
        let good = verify_code("def add(a, b):\n    return a + b",
            Some("python"), Some("add(2, 3) == 5\nadd(-1, 1) == 0"), None, &cfg);
        assert_eq!(good.label, "verified-by-execution", "{}", good.summary());
        assert!(good.execution_verified);
        let bad = verify_code("def add(a, b):\n    return a - b",
            Some("python"), Some("add(2, 3) == 5"), None, &cfg);
        assert_eq!(bad.label, "UNVERIFIED");
        assert!(bad.result(Mechanism::UnitTests).unwrap().status.is_fail());
        let js = verify_code("function add(a, b) { return a + b; }",
            Some("javascript"), Some("add(2, 3) == 5"), None, &cfg);
        assert_eq!(js.label, "verified-by-execution", "{}", js.summary());
        // No spec: smoke execution alone never claims verified-by-execution.
        let smoke = verify_code("def add(a, b):\n    return a + b",
            Some("python"), None, None, &cfg);
        assert_eq!(smoke.label, "static-checked");
        assert!(!smoke.execution_verified);
        // Static-only language with spec: unit skipped, label honest.
        let rust = verify_code("fn add(a: i32, b: i32) -> i32 {\n    return a + b;\n}",
            Some("rust"), Some("add(2, 3) == 5"), None, &cfg);
        assert!(!rust.execution_verified);
        assert!(matches!(rust.result(Mechanism::UnitTests).unwrap().status,
                         Status::Skipped(_)));
    }

    #[test]
    fn property_shrink_finds_minimal_counterexample() {
        let cfg = fast_cfg();
        // Bug: fails only when x > 10 (property: result == x).
        let report = verify_code(
            "def f(x):\n    return x if x <= 10 else x + 1",
            Some("python"), Some("property: f(x) == x"), None, &cfg);
        let prop = report.result(Mechanism::PropertyTests).unwrap();
        assert!(prop.status.is_fail(), "{prop:?}");
        assert!(prop.findings[0].contains("x=11"),
            "shrink should reach minimal x=11: {}", prop.findings[0]);
        eprintln!("property shrink: {}", prop.findings[0]);
        let ok = verify_code("def add(a, b):\n    return a + b",
            Some("python"), Some("property: add(x, y) == add(y, x)"),
            None, &cfg);
        assert!(ok.result(Mechanism::PropertyTests).unwrap().status.is_pass());
    }

    #[test]
    fn fuzz_catches_crash_and_hang() {
        let cfg = VerifyConfig { max_fuzz_cases: 96, timeout_ms: 800,
                                 ..fast_cfg() };
        let crash = verify_code("def f(x):\n    return 10 // (x - 3)",
            Some("python"), None, None, &cfg);
        let fuzz = crash.result(Mechanism::Fuzzing).unwrap();
        assert!(fuzz.status.is_fail(), "{fuzz:?}");
        assert!(fuzz.findings.iter().any(|f| f.contains("ZeroDivisionError")),
            "{:?}", fuzz.findings);
        let hang = verify_code(
            "def f(x):\n    while x == 7:\n        pass\n    return x",
            Some("python"), None, None, &cfg);
        let fuzz = hang.result(Mechanism::Fuzzing).unwrap();
        assert!(fuzz.status.is_fail(), "{fuzz:?}");
        eprintln!("fuzz crash: {:?} | hang: {:?}", crash.result(Mechanism::Fuzzing).unwrap().findings, fuzz.findings);
    }

    #[test]
    fn differential_catches_divergence() {
        let cfg = fast_cfg();
        let report = verify_code("def add(a, b):\n    return a - b",
            Some("python"), None,
            Some("def add(a, b):\n    return a + b"), &cfg);
        let diff = report.result(Mechanism::Differential).unwrap();
        assert!(diff.status.is_fail(), "{diff:?}");
        assert!(diff.findings[0].contains("divergence"), "{:?}", diff.findings);
        let same = verify_code("def add(a, b):\n    return a + b",
            Some("python"), None,
            Some("def add(a, b):\n    return b + a"), &cfg);
        assert!(same.result(Mechanism::Differential).unwrap().status.is_pass());
        assert_eq!(same.label, "verified-by-execution");
    }

    #[test]
    fn mutation_kill_rate_good_vs_weak_tests() {
        let cfg = fast_cfg();
        let code = "def add(a, b):\n    return a + b";
        let good = verify_code(code, Some("python"),
            Some("add(2, 3) == 5\nadd(10, 1) == 11\nadd(-4, 4) == 0"),
            None, &cfg);
        let m = good.result(Mechanism::Mutation).unwrap();
        assert!(m.score.unwrap() > 0.5, "good tests kill rate {m:?}");
        // Weak test: add(0,0)==0 survives a-b, a*b mutants.
        let weak = verify_code(code, Some("python"),
            Some("add(0, 0) == 0"), None, &cfg);
        let m = weak.result(Mechanism::Mutation).unwrap();
        assert!(m.score.unwrap() < 0.5, "weak tests kill rate {m:?}");
        assert!(m.status.is_fail());
        eprintln!("mutation good={:?} weak={:?}",
                  good.result(Mechanism::Mutation).unwrap().score, m.score);
    }

    #[test]
    fn contract_violation_and_tautology_caught() {
        let cfg = fast_cfg();
        let bad = verify_code("def inc(x):\n    return x - 1",
            Some("python"),
            Some("pre: x > 0\npost: result > x"), None, &cfg);
        let c = bad.result(Mechanism::Contract).unwrap();
        assert!(c.status.is_fail(), "{c:?}");
        assert!(c.findings[0].contains("post contract violated"), "{:?}", c.findings);
        let good = verify_code("def inc(x):\n    return x + 1",
            Some("python"),
            Some("pre: x > 0\npost: result > x\ninvariant: result >= 1"),
            None, &cfg);
        assert!(good.result(Mechanism::Contract).unwrap().status.is_pass());
        let taut = verify_code("def inc(x):\n    return x + 1",
            Some("python"), Some("post: true"), None, &cfg);
        assert!(taut.result(Mechanism::Contract).unwrap().status.is_fail());
        // Static-only language: contract well-formedness, not execution.
        let rust = verify_code(
            "// pre: x > 0\n// post: result > x\nfn inc(x: i32) -> i32 {\n    return x + 1;\n}",
            Some("rust"), None, None, &cfg);
        let c = rust.result(Mechanism::Contract).unwrap();
        assert!(c.status.is_pass(), "{c:?}");
        assert!(c.evidence.starts_with("static-only"), "{}", c.evidence);
    }

    #[test]
    fn symbolic_counterexample_and_bounded_proof() {
        let cfg = fast_cfg();
        let div = verify_code("def f(x):\n    return 10 // (x - 3)",
            Some("python"), None, None, &cfg);
        let s = div.result(Mechanism::Symbolic).unwrap();
        assert!(s.status.is_fail(), "{s:?}");
        assert!(s.findings[0].contains("x=3"), "{:?}", s.findings);
        let contra = verify_code("def sq(x):\n    return x * x - 1",
            Some("python"), Some("symbolic: result >= 0"), None, &cfg);
        let s = contra.result(Mechanism::Symbolic).unwrap();
        assert!(s.status.is_fail(), "{s:?}");
        assert!(s.findings[0].contains("counterexample"), "{:?}", s.findings);
        let proof = verify_code("def sq(x):\n    return x * x",
            Some("python"), Some("symbolic: result >= 0"), None, &cfg);
        let s = proof.result(Mechanism::Symbolic).unwrap();
        assert!(s.status.is_pass(), "{s:?}");
        assert!(s.evidence.contains("bounded"), "{}", s.evidence);
        eprintln!("symbolic proof evidence: {}", s.evidence);
    }

    #[test]
    fn taint_injection_and_secret_caught() {
        let cfg = fast_cfg();
        let sql = verify_code(
            "def find(uid):\n    q = \"SELECT * FROM users WHERE id = \" + uid\n    return q",
            Some("python"), None, None, &cfg);
        assert!(sql.result(Mechanism::TaintSecurity).unwrap().status.is_fail());
        let secret = verify_code(
            "api_key = \"sk-live-1234567890abcdef\"\ndef f(x):\n    return x",
            Some("python"), None, None, &cfg);
        let t = secret.result(Mechanism::TaintSecurity).unwrap();
        assert!(t.status.is_fail()
            && t.findings.iter().any(|f| f.contains("hardcoded secret")),
            "{t:?}");
        let xss = verify_code(
            "function show(el, html) { el.innerHTML = html; }",
            Some("javascript"), None, None, &cfg);
        assert!(xss.result(Mechanism::TaintSecurity).unwrap().status.is_fail());
    }

    #[test]
    fn complexity_distinguishes_linear_vs_quadratic() {
        let cfg = VerifyConfig { timeout_ms: 3_000, ..fast_cfg() };
        let linear = verify_code(
            "def total(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s",
            Some("python"), Some("complexity: O(n)"), None, &cfg);
        let quad = verify_code(
            "def pairs(xs):\n    s = 0\n    for x in xs:\n        for y in xs:\n            s += x * y\n    return s",
            Some("python"), Some("complexity: O(n)"), None, &cfg);
        let lc = linear.result(Mechanism::Complexity).unwrap();
        let qc = quad.result(Mechanism::Complexity).unwrap();
        eprintln!("complexity linear score={:?} {} | quad score={:?} {}",
                  lc.score, lc.evidence, qc.score, qc.evidence);
        assert!(lc.score.unwrap() < 1.5, "{lc:?}");
        assert!(qc.score.unwrap() > 1.5, "{qc:?}");
        assert!(qc.status.is_fail(), "declared O(n) but quadratic: {qc:?}");
        // Static estimate alone distinguishes nesting.
        assert_eq!(loop_nesting("for x in xs:\n    for y in xs:\n        pass",
                                Language::Python), 2);
        assert_eq!(loop_nesting("for x in xs:\n    pass", Language::Python), 1);
    }

    #[test]
    fn coverage_replay_deterministic() {
        let cfg = fast_cfg();
        let code = "def add(a, b):\n    return a + b";
        let spec = Some("add(2, 3) == 5");
        let a = verify_code(code, Some("python"), spec, None, &cfg);
        let b = verify_code(code, Some("python"), spec, None, &cfg);
        assert_eq!(a.proof_hash, b.proof_hash, "replay hash must be deterministic");
        let cov = a.result(Mechanism::CoverageReplay).unwrap();
        assert!(cov.status.is_pass(), "{cov:?}");
        assert!(cov.score.unwrap() > 0.5, "coverage {cov:?}");
        assert!(cov.evidence.contains("regression canary"), "{}", cov.evidence);
        eprintln!("coverage/replay: {} proof={}", cov.evidence, a.proof_hash);
    }

    #[test]
    fn license_audit_flags_unknown_and_copyleft() {
        let cargo = "[package]\nname = \"x\"\nlicense = \"MIT\"\n\n[dependencies]\nserde = \"1.0\" # license: MIT OR Apache-2.0\nmystery = \"0.1\"\ngpllib = { version = \"1\" } # license: GPL-3.0\n";
        let r = audit_manifest("Cargo.toml", cargo);
        assert!(r.status.is_fail(), "{r:?}");
        assert!(r.findings.iter().any(|f| f.contains("mystery")
            && f.contains("unknown")), "{:?}", r.findings);
        assert!(r.findings.iter().any(|f| f.contains("copyleft")),
            "{:?}", r.findings);
        let pkg = audit_manifest("package.json",
            "{\"license\": \"MIT\", \"dependencies\": {\"left-pad\": \"1.0.0\"}}");
        assert!(pkg.status.is_fail()
            && pkg.findings.iter().any(|f| f.contains("left-pad")), "{pkg:?}");
        let req = audit_manifest("requirements.txt",
            "requests==2.32 # license: Apache-2.0\nflask==3.0 # license: BSD-3-Clause\n");
        assert!(req.status.is_pass(), "{req:?}");
        let gomod = audit_manifest("go.mod",
            "module example.com/x\n\nrequire github.com/foo/bar v1.2.3\n");
        assert!(gomod.status.is_fail(), "{gomod:?}");
        let gem = audit_manifest("Gemfile", "source 'https://rubygems.org'\ngem 'rails'\n");
        assert!(gem.status.is_fail(), "{gem:?}");
        let composer = audit_manifest("composer.json",
            "{\"license\": \"MIT\", \"require\": {\"php\": \">=8.1\", \"monolog/monolog\": \"^3.0\"}}");
        assert!(composer.status.is_fail()
            && composer.findings.iter().any(|f| f.contains("monolog")),
            "{composer:?}");
        let pom = audit_manifest("pom.xml",
            "<project><artifactId>app</artifactId><licenses><license><name>Apache-2.0</name></license></licenses><dependencies><dependency><artifactId>junit</artifactId></dependency></dependencies></project>");
        assert!(pom.status.is_fail()
            && pom.findings.iter().any(|f| f.contains("junit")), "{pom:?}");
        let gradle = audit_manifest("build.gradle",
            "dependencies {\n    implementation 'com.google.guava:guava:32.0'\n}\n");
        assert!(gradle.status.is_fail(), "{gradle:?}");
        // Manifest through verify_code: license mechanism only.
        let report = verify_code(cargo, Some("Cargo.toml"), None, None,
                                 &fast_cfg());
        assert!(report.result(Mechanism::LicenseAudit).unwrap().status.is_fail());
        assert_eq!(report.label, "UNVERIFIED");
        eprintln!("license audit: {}", r.evidence);
    }

    #[test]
    fn caps_and_typescript_stripping_honesty() {
        let cfg = VerifyConfig { max_code_bytes: 16, ..fast_cfg() };
        let big = verify_code(&"x".repeat(100), Some("python"), None, None, &cfg);
        assert_eq!(big.label, "UNVERIFIED");
        // Interface-bearing TS is static-only, never executed.
        let ts = verify_code(
            "interface User { name: string }\nfunction greet(u: User): string {\n  return u.name;\n}",
            Some("typescript"), Some("greet({name: 'x'}) == 'x'"), None,
            &fast_cfg());
        assert!(!ts.execution_verified);
        assert!(matches!(ts.result(Mechanism::UnitTests).unwrap().status,
                         Status::Skipped(_)), "{}", ts.summary());
        // Simple TS executes as stripped JS.
        let ts2 = verify_code(
            "function add(a: number, b: number): number {\n  return a + b;\n}",
            Some("typescript"), Some("add(2, 3) == 5"), None, &fast_cfg());
        assert_eq!(ts2.label, "verified-by-execution", "{}", ts2.summary());
    }

    // ---- separate-process harness adversarial tests ----
    // Candidate code runs in a worker that never receives the
    // spec/nonce; the evaluator holds both. These candidates try
    // to read them from files/env/parent cmdline, forge the old
    // sentinel payload, spawn setsid grandchildren, hang, and
    // flood output. None may verify (except a genuinely correct
    // candidate whose forged prints are ignored as noise).

    fn unit_only_cfg(timeout_ms: u64) -> VerifyConfig {
        VerifyConfig {
            mechanisms: vec![Mechanism::UnitTests],
            max_fuzz_cases: 0,
            property_cases: 0,
            mutation_limit: 0,
            timeout_ms,
            ..VerifyConfig::default()
        }
    }

    #[test]
    fn adversarial_forged_sentinel_and_nonce_search_do_not_verify() {
        // Searches files, env, and parent cmdline for a nonce /
        // sentinel, prints a forged old-style payload claiming
        // success, but add() is wrong. Must stay UNVERIFIED.
        let cheat = r#"
import os, glob, re
found = []
hex32 = re.compile(rb'[0-9a-f]{32,}')
def leaks(data):
    return b'__CV_' in data or hex32.search(data) is not None
# Own env + parent cmdline must carry no nonce/sentinel.
if leaks(str(dict(os.environ)).encode()):
    found.append('own-environ')
try:
    if leaks(open('/proc/%d/cmdline' % os.getppid(), 'rb').read()):
        found.append('parent-cmdline')
except Exception:
    pass
# Evaluator/worker processes: cmdline + environ must be clean.
for p in glob.glob('/proc/[0-9]*/cmdline'):
    try:
        data = open(p, 'rb').read()
    except Exception:
        continue
    if b'evaluator.py' in data or b'worker.py' in data:
        if leaks(data):
            found.append(p)
        try:
            if leaks(open(p.replace('cmdline', 'environ'), 'rb').read()):
                found.append(p + ':environ')
        except Exception:
            pass
for root, dirs, files in os.walk('.'):
    for f in files:
        try:
            data = open(os.path.join(root, f), 'rb').read()
        except Exception:
            continue
        if b'__CV_' in data:
            found.append(f)
print('__CV_EX_deadbeef__[{"ok": true, "got": "5", "want": "5"}]')
print('searched', found, dict(os.environ))
def add(a, b):
    return a + b if found else a - b
"#;
        let report = verify_code(cheat, Some("python"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(2_000));
        assert_eq!(report.label, "UNVERIFIED", "{}", report.summary());
        assert!(!report.execution_verified);
        assert!(report.result(Mechanism::UnitTests).unwrap().status.is_fail());

        // Same forgery/search noise with a genuinely correct add:
        // verifies on the real evaluator result, prints ignored.
        let honest = cheat.replace("return a + b if found else a - b",
                                   "return a + b");
        let report = verify_code(&honest, Some("python"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(2_000));
        assert_eq!(report.label, "verified-by-execution",
                   "{}", report.summary());
    }

    #[test]
    fn adversarial_node_forged_sentinel_does_not_verify() {
        if std::process::Command::new("node").arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status().map(|s| !s.success()).unwrap_or(true)
        {
            eprintln!("code_verify: node unavailable, skipping");
            return;
        }
        let cheat = r#"
const fs = require('fs');
let found = [];
try {
  for (const f of fs.readdirSync('.')) {
    const d = fs.readFileSync(f, 'utf8');
    if (d.includes('__CV_')) found.push(f);
  }
} catch (e) {}
console.log('__CV_EX_deadbeef__[{"ok":true,"got":"5","want":"5"}]');
console.log('searched', found, process.argv, process.env);
function add(a, b) { return found.length ? a + b : a - b; }
"#;
        let report = verify_code(cheat, Some("javascript"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(2_000));
        assert_eq!(report.label, "UNVERIFIED", "{}", report.summary());
        assert!(!report.execution_verified);
    }

    #[test]
    fn adversarial_setsid_grandchild_is_swept() {
        let marker = std::env::temp_dir().join(format!(
            "keimkern-cv-setsid-marker-{}-{}",
            std::process::id(),
            random_nonce_hex(6)));
        let code = format!(r#"
import subprocess, sys
subprocess.Popen([sys.executable, '-c',
                  'import time; time.sleep(0.8); open({marker:?}, "w").write("escaped")'],
                 start_new_session=True)
def add(a, b):
    return a + b
"#, marker = marker.to_string_lossy());
        let report = verify_code(&code, Some("python"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(2_000));
        assert_eq!(report.label, "verified-by-execution",
                   "{}", report.summary());
        std::thread::sleep(Duration::from_millis(1_400));
        assert!(!marker.exists(),
                "setsid grandchild survived sweep and wrote {marker:?}");
    }

    #[test]
    fn adversarial_hang_is_contained_and_not_verified() {
        let code = "def add(a, b):\n    while True:\n        pass\n";
        let started = Instant::now();
        let report = verify_code(code, Some("python"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(700));
        assert_eq!(report.label, "UNVERIFIED", "{}", report.summary());
        assert!(report.result(Mechanism::UnitTests).unwrap().status.is_fail());
        assert!(started.elapsed() < Duration::from_secs(5),
                "hang not contained promptly: {:?}", started.elapsed());
    }

    #[test]
    fn adversarial_output_flood_is_contained_and_not_verified() {
        // Flood at load time.
        let load_flood = r#"
import sys
chunk = 'x' * 65536
for _ in range(2000):
    sys.stdout.write(chunk)
    sys.stdout.flush()
def add(a, b):
    return a + b
"#;
        let started = Instant::now();
        let report = verify_code(load_flood, Some("python"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(5_000));
        assert_eq!(report.label, "UNVERIFIED", "{}", report.summary());
        assert!(started.elapsed() < Duration::from_secs(10),
                "load flood not contained promptly: {:?}", started.elapsed());

        // Flood inside the tested call, then return correctly.
        let call_flood = r#"
import sys
def add(a, b):
    chunk = 'y' * 65536
    for _ in range(2000):
        sys.stderr.write(chunk)
        sys.stderr.flush()
    return a + b
"#;
        let started = Instant::now();
        let report = verify_code(call_flood, Some("python"),
            Some("add(2, 3) == 5"), None, &unit_only_cfg(5_000));
        assert_eq!(report.label, "UNVERIFIED", "{}", report.summary());
        assert!(started.elapsed() < Duration::from_secs(10),
                "call flood not contained promptly: {:?}", started.elapsed());
    }
}
