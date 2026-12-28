//! Local-only, non-executing language and toolchain discovery for MCP.
use crate::workspace;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

const MAX_LANGUAGES: usize = 24;
const MAX_TOOLS: usize = 32;
const MAX_GUIDANCE: usize = 8;

#[derive(Clone, Copy)]
struct Language {
    name: &'static str,
    extensions: &'static [&'static str],
    markers: &'static [&'static str],
    tools: &'static [&'static str],
}
const LANGUAGES: &[Language] = &[
    Language {
        name: "rust",
        extensions: &["rs"],
        markers: &["Cargo.toml"],
        tools: &[
            "cargo",
            "rustc",
            "rustfmt",
            "clippy-driver",
            "rust-analyzer",
        ],
    },
    Language {
        name: "python",
        extensions: &["py", "pyi"],
        markers: &["pyproject.toml", "requirements.txt", "setup.py", "Pipfile"],
        tools: &["python3", "python", "ruff", "black", "mypy", "pytest"],
    },
    Language {
        name: "javascript",
        extensions: &["js", "jsx", "mjs", "cjs"],
        markers: &["package.json"],
        tools: &["node", "npm", "pnpm", "yarn", "eslint", "prettier"],
    },
    Language {
        name: "typescript",
        extensions: &["ts", "tsx", "mts", "cts"],
        markers: &["tsconfig.json"],
        tools: &["node", "npm", "pnpm", "yarn", "tsc", "eslint", "prettier"],
    },
    Language {
        name: "go",
        extensions: &["go"],
        markers: &["go.mod"],
        tools: &["go", "gofmt", "golangci-lint"],
    },
    Language {
        name: "c",
        extensions: &["c", "h"],
        markers: &["CMakeLists.txt", "Makefile"],
        tools: &["cc", "clang", "clang-format", "clang-tidy", "cmake"],
    },
    Language {
        name: "cpp",
        extensions: &["cc", "cpp", "cxx", "hpp", "hh", "hxx"],
        markers: &["CMakeLists.txt"],
        tools: &["c++", "g++", "clang++", "clang-format", "cmake"],
    },
    Language {
        name: "java",
        extensions: &["java"],
        markers: &["pom.xml", "build.gradle", "build.gradle.kts"],
        tools: &["javac", "java", "mvn", "gradle"],
    },
    Language {
        name: "kotlin",
        extensions: &["kt", "kts"],
        markers: &["build.gradle.kts"],
        tools: &["kotlinc", "gradle"],
    },
    Language {
        name: "swift",
        extensions: &["swift"],
        markers: &["Package.swift"],
        tools: &["swift", "swiftformat", "swiftlint"],
    },
    Language {
        name: "csharp",
        extensions: &["cs"],
        markers: &[".sln", ".csproj"],
        tools: &["dotnet", "csc", "dotnet-format"],
    },
    Language {
        name: "ruby",
        extensions: &["rb"],
        markers: &["Gemfile"],
        tools: &["ruby", "bundle", "rubocop", "rspec"],
    },
    Language {
        name: "php",
        extensions: &["php"],
        markers: &["composer.json"],
        tools: &["php", "composer", "phpunit", "phpstan"],
    },
    Language {
        name: "shell",
        extensions: &["sh", "bash", "zsh"],
        markers: &[],
        tools: &["bash", "shellcheck", "shfmt"],
    },
    Language {
        name: "lua",
        extensions: &["lua"],
        markers: &[],
        tools: &["lua", "luacheck", "stylua"],
    },
    Language {
        name: "elixir",
        extensions: &["ex", "exs"],
        markers: &["mix.exs"],
        tools: &["elixir", "mix"],
    },
    Language {
        name: "dart",
        extensions: &["dart"],
        markers: &["pubspec.yaml"],
        tools: &["dart", "flutter"],
    },
    Language {
        name: "scala",
        extensions: &["scala", "sc"],
        markers: &["build.sbt"],
        tools: &["scala", "scalac", "sbt"],
    },
    Language {
        name: "haskell",
        extensions: &["hs", "lhs"],
        markers: &[".cabal", "stack.yaml"],
        tools: &["ghc", "cabal", "stack"],
    },
];

fn filename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}
fn language_for_path(path: &str) -> BTreeSet<&'static str> {
    let base = filename(path);
    let lower = base.to_ascii_lowercase();
    let ext = lower.rsplit_once('.').map(|(_, ext)| ext).unwrap_or("");
    LANGUAGES
        .iter()
        .filter(|lang| {
            lang.extensions.iter().any(|e| *e == ext)
                || lang.markers.iter().any(|m| {
                    if m.starts_with('.') {
                        lower.ends_with(m)
                    } else {
                        base == *m
                    }
                })
        })
        .map(|l| l.name)
        .collect()
}
pub fn detect(root: &Path) -> Result<Value, String> {
    let snapshot = workspace::scan_project(root)?;
    let mut detected = BTreeSet::new();
    for path in &snapshot.files {
        detected.extend(language_for_path(path));
    }
    let names = detected.into_iter().take(MAX_LANGUAGES).collect::<Vec<_>>();
    Ok(
        json!({"languages": names, "files_scanned": snapshot.files.len(), "scan_truncated": snapshot.truncated, "scope": "bounded text-file scan; symlinks, hidden/credential paths, and common build/dependency folders excluded"}),
    )
}
fn on_path(binary: &str) -> bool {
    let paths = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .unwrap_or_default();
    paths.iter().any(|dir| {
        let candidate = dir.join(binary);
        candidate.is_file() && {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                candidate
                    .metadata()
                    .map(|m| m.permissions().mode() & 0o111 != 0)
                    .unwrap_or(false)
            }
            #[cfg(not(unix))]
            {
                true
            }
        }
    })
}
fn detected_names(root: &Path) -> Result<Vec<&'static str>, String> {
    let data = detect(root)?;
    Ok(data["languages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter_map(|n| LANGUAGES.iter().find(|l| l.name == n).map(|l| l.name))
        .collect())
}
pub fn status(root: &Path) -> Result<Value, String> {
    let languages = detected_names(root)?;
    let mut tools = BTreeSet::new();
    let mut entries = Vec::new();
    for name in &languages {
        let lang = LANGUAGES.iter().find(|l| l.name == *name).unwrap();
        let available = lang
            .tools
            .iter()
            .copied()
            .filter(|t| on_path(t))
            .collect::<Vec<_>>();
        tools.extend(available.iter().copied());
        entries.push(json!({"language": name, "installed_tools": available, "missing_tools": lang.tools.iter().filter(|t| !on_path(t)).copied().collect::<Vec<_>>(), "parser": parser_availability(name), "capabilities": {"format": available.iter().any(|t| formatter(*t)), "type_check": available.iter().any(|t| type_checker(*t)), "test": available.iter().any(|t| test_runner(*t)), "execute_via_mcp": false}}));
    }
    let mut listed = tools.into_iter().take(MAX_TOOLS).collect::<Vec<_>>();
    listed.sort();
    Ok(
        json!({"languages": languages, "tool_presence_only": true, "versions": "not queried; no executables are launched", "installed_tools": listed, "language_status": entries, "output_truncated_at_tools": false}),
    )
}
fn formatter(t: &str) -> bool {
    matches!(
        t,
        "rustfmt"
            | "black"
            | "ruff"
            | "prettier"
            | "clang-format"
            | "gofmt"
            | "swiftformat"
            | "shfmt"
            | "stylua"
    )
}
fn type_checker(t: &str) -> bool {
    matches!(
        t,
        "rustc" | "mypy" | "tsc" | "go" | "clang-tidy" | "javac" | "dotnet" | "phpstan" | "ghc"
    )
}
fn test_runner(t: &str) -> bool {
    matches!(
        t,
        "cargo"
            | "pytest"
            | "npm"
            | "pnpm"
            | "yarn"
            | "go"
            | "mvn"
            | "gradle"
            | "rspec"
            | "phpunit"
            | "mix"
            | "flutter"
            | "cabal"
            | "stack"
    )
}
fn parser_availability(language: &str) -> &'static str {
    match language {
        "rust" => "syn parser available",
        "python" | "javascript" | "typescript" | "go" | "c" | "cpp" | "java" => {
            #[cfg(all(feature = "tree-sitter-symbols", not(target_os = "android")))]
            {
                "tree-sitter grammar available"
            }
            #[cfg(not(all(feature = "tree-sitter-symbols", not(target_os = "android"))))]
            {
                "no bundled parser; basic language detection only"
            }
        }
        _ => "no bundled parser; basic language detection only",
    }
}
pub fn check_plan(root: &Path) -> Result<Value, String> {
    let status = status(root)?;
    let plans = status["language_status"].as_array().into_iter().flatten().map(|entry| {
        let lang = entry["language"].as_str().unwrap_or("unknown");
        let installed = entry["installed_tools"].as_array().cloned().unwrap_or_default();
        json!({"language": lang, "available_actions": ["format", "check", "test", "lint"], "recommended_installed_adapters": installed, "execution": "plan only; MCP does not execute checks or modify files"})
    }).collect::<Vec<_>>();
    Ok(json!({"plans": plans, "bounded": true}))
}
pub fn install_options(root: &Path) -> Result<Value, String> {
    let status = status(root)?;
    let mut options = Vec::new();
    for entry in status["language_status"].as_array().into_iter().flatten() {
        let language = entry["language"].as_str().unwrap_or("unknown");
        let missing = entry["missing_tools"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        if !missing.is_empty() && options.len() < MAX_GUIDANCE {
            options.push(json!({"language": language, "missing_tools": missing, "guidance": "Use the project's existing documented setup (for example its README or manifest) or your operating system's package manager after independently reviewing the source and package. This broker will not download or install anything."}));
        }
    }
    Ok(json!({"options": options, "side_effects": false, "requires_separate_user_action": true}))
}

/// Curated external MCP options. This reports PATH presence only and never starts, installs,
/// indexes, or configures a server. The existing Harness Plugins UI remains the opt-in host.
pub fn optional_mcp_integrations(root: &Path) -> Result<Value, String> {
    let languages = detected_names(root)?;
    let has_js_ts = languages
        .iter()
        .any(|language| matches!(*language, "javascript" | "typescript"));
    let uvx_present = on_path("uvx");
    let python_present = on_path("python3") || on_path("python");
    let node_present = on_path("node");
    let npx_present = on_path("npx");
    let git_present = on_path("git");
    let ast_grep_cli_present = on_path("ast-grep") || on_path("sg");
    let runtimes = json!({
        "uvx_present": uvx_present,
        "python_present": python_present,
        "node_present": node_present,
        "npx_present": npx_present,
        "git_present": git_present,
        "ast_grep_cli_present": ast_grep_cli_present,
        "versions_queried": false
    });
    let entries = vec![
        json!({
            "id": "jcodemunch-mcp",
            "upstream": "https://github.com/jgravelle/jcodemunch-mcp",
            "package": "jcodemunch-mcp (Python; uvx quickstart)",
            "selected_over": "Serena",
            "why": "Optional local code index/search complement; does not replace the bounded workspace map or verified project memory.",
            "requirements": ["uvx and a compatible Python environment"],
            "runtime_present": runtimes["uvx_present"],
            "risk_notes": ["Pin and review an approved current release; upstream license terms require review for commercial use.", "Disable savings telemetry and remote summaries unless separately approved.", "Indexing persists source-derived data outside the project; indexing and cleanup must be explicit.", "Restrict tools to bounded-root indexing and retrieval; do not expose destructive cache controls by default."],
            "activation": "manual project opt-in in Craft Anything Settings > Plugins; no server is launched by this broker"
        }),
        json!({
            "id": "mast",
            "upstream": "https://github.com/SpikedPunchVictim/mast",
            "package": "@spikedpunch/mast",
            "selected_over": "RepoMapper",
            "why": "Optional declaration/relationship search for JavaScript and TypeScript; RepoMapper overlaps the existing broad map more and is not selected by default.",
            "requirements": ["Node.js >=22", "native module support"],
            "project_relevant": has_js_ts,
            "runtime_present": runtimes["node_present"],
            "risk_notes": ["Only supports JavaScript/TypeScript and Markdown indexing; do not infer absence from unsupported files.", "Indexing creates local .mast state and may use substantial disk/RAM; initialize only when requested."],
            "activation": "manual project opt-in; broker does not install or index"
        }),
        json!({
            "id": "ast-grep-mcp",
            "upstream": "https://github.com/ast-grep/ast-grep-mcp",
            "package": "sg-mcp / ast-grep-server (official Python MCP project)",
            "requirements": ["uvx", "Python >=3.13", "separate ast-grep CLI"],
            "runtime_present": uvx_present && ast_grep_cli_present,
            "risk_notes": ["Upstream labels the server experimental.", "Use for bounded structural search/rule testing only; it does not provide a verified rewrite operation.", "Pin and review the source revision; constrain project_folder and result counts."],
            "activation": "manual on-demand; absent prerequisites leave this capability unavailable"
        }),
        json!({
            "id": "modelcontextprotocol-server-memory",
            "upstream": "https://github.com/modelcontextprotocol/servers/tree/main/src/memory",
            "package": "@modelcontextprotocol/server-memory",
            "requirements": ["Node.js >=24", "npm/npx or an explicitly installed package"],
            "runtime_present": node_present && npx_present,
            "risk_notes": ["Reference/educational implementation, not production-ready by upstream's statement.", "Use a separate absolute project-owned MEMORY_FILE_PATH, reviewed writes, and explicit retention/deletion.", "Never replace verified project memory or import chat/user memories."],
            "activation": "off by default; separate project graph, on demand"
        }),
        json!({
            "id": "mcp-server-git",
            "upstream": "https://github.com/modelcontextprotocol/servers/tree/main/src/git",
            "package": "mcp-server-git (official Python reference server)",
            "requirements": ["Python >=3.11", "Git", "uvx or explicit package installation"],
            "runtime_present": python_present && git_present,
            "risk_notes": ["Early-development reference server; scope to one canonical worktree.", "Prefer status/diff/log/show read tools; separately gate add/reset/commit/checkout/merge.", "No push/fetch/pull capability is documented by the server."],
            "activation": "off by default; read-only tools on demand"
        }),
    ];
    Ok(json!({
        "project_languages": languages,
        "runtime_presence": runtimes,
        "integrations": entries,
        "selected_choices": {"code_index": "jcodemunch-mcp", "declaration_search": "mast"},
        "alternatives_not_selected_by_default": {"serena": "broader LSP/editing/memory overlap and language-server setup", "repomapper": "overlaps broad workspace mapping; MAST adds targeted declaration/relationship search"},
        "side_effects": false,
        "launches_or_installs": false,
        "versions_verified": false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "broker-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn detects_requested_languages_and_unknown_is_empty() {
        let t = Temp::new();
        for f in [
            "main.rs",
            "app.py",
            "index.ts",
            "web.js",
            "main.go",
            "native.cpp",
            "mystery.unknown",
        ] {
            fs::write(t.0.join(f), "").unwrap();
        }
        let got = detect(&t.0).unwrap();
        let names = got["languages"].as_array().unwrap();
        for n in ["rust", "python", "typescript", "javascript", "go", "cpp"] {
            assert!(names.iter().any(|v| v == n), "{n}");
        }
        assert!(!names.iter().any(|v| v == "mystery"));
    }
    #[test]
    fn path_lookup_uses_only_explicit_test_path_and_ignores_build_symlink_and_credentials() {
        let t = Temp::new();
        fs::write(t.0.join("a.py"), "").unwrap();
        fs::write(t.0.join(".env"), "").unwrap();
        fs::create_dir_all(t.0.join("target")).unwrap();
        fs::write(t.0.join("target/hidden.rs"), "").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("a.py", t.0.join("linked.py")).unwrap();
        let bindir = t.0.join("bin");
        fs::create_dir_all(&bindir).unwrap();
        let binary = bindir.join("pytest");
        fs::write(&binary, "test").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let old = std::env::var_os("PATH");
        std::env::set_var("PATH", &bindir);
        let s = status(&t.0).unwrap();
        assert!(s["language_status"][0]["installed_tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "pytest"));
        assert_eq!(s["versions"], "not queried; no executables are launched");
        if let Some(p) = old {
            std::env::set_var("PATH", p)
        } else {
            std::env::remove_var("PATH")
        }
        let d = detect(&t.0).unwrap();
        assert_eq!(d["languages"].as_array().unwrap().len(), 1);
    }
    #[test]
    fn install_guidance_is_side_effect_free() {
        let t = Temp::new();
        fs::write(t.0.join("main.rs"), "").unwrap();
        let before = fs::read_dir(&t.0).unwrap().count();
        let result = install_options(&t.0).unwrap();
        assert_eq!(result["side_effects"], false);
        assert_eq!(result["requires_separate_user_action"], true);
        assert_eq!(fs::read_dir(&t.0).unwrap().count(), before);
    }
    #[test]
    fn bounds_language_and_guidance_outputs() {
        let t = Temp::new();
        for i in 0..30 {
            fs::write(t.0.join(format!("x{i}.rs")), "").unwrap();
        }
        assert!(detect(&t.0).unwrap()["languages"].as_array().unwrap().len() <= MAX_LANGUAGES);
        assert!(
            install_options(&t.0).unwrap()["options"]
                .as_array()
                .unwrap()
                .len()
                <= MAX_GUIDANCE
        );
    }

    #[test]
    fn optional_mcp_catalog_is_read_only_and_marks_language_limited_tools() {
        let t = Temp::new();
        fs::write(t.0.join("main.rs"), "").unwrap();
        let before = fs::read_dir(&t.0).unwrap().count();
        let catalog = optional_mcp_integrations(&t.0).unwrap();
        assert_eq!(catalog["side_effects"], false);
        assert_eq!(catalog["launches_or_installs"], false);
        assert_eq!(catalog["versions_verified"], false);
        assert_eq!(catalog["selected_choices"]["code_index"], "jcodemunch-mcp");
        assert_eq!(catalog["selected_choices"]["declaration_search"], "mast");
        let mast = catalog["integrations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "mast")
            .unwrap();
        assert_eq!(mast["project_relevant"], false);
        assert_eq!(fs::read_dir(&t.0).unwrap().count(), before);
    }
}
