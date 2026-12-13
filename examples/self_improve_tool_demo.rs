//! Demo: self-improvement fixture + tool sandbox/MCP smoke.
//! Standalone: rustc --edition 2021 --cfg keim_standalone \
//!   examples/self_improve_tool_demo.rs -o /tmp/demo && /tmp/demo
//! MCP stdio server mode: /tmp/demo --mcp-sandbox

#[path = "../src/self_improve.rs"]
mod self_improve;
#[path = "../src/tool_sandbox.rs"]
mod tool_sandbox;

use self_improve::{refusal_audit_jsonl, run_fixture};
use tool_sandbox::{parse_json, Json, McpToolClient, McpToolServer, SandboxConfig, ToolSandbox};

fn main() {
    if std::env::args().any(|a| a == "--mcp-sandbox") {
        let sandbox = ToolSandbox::new_temp(SandboxConfig::default()).unwrap();
        let mut server = McpToolServer::new(sandbox);
        let stdin = std::io::stdin();
        let mut reader = stdin.lock();
        let mut writer = std::io::stdout();
        server.serve_stdio(&mut reader, &mut writer).unwrap();
        return;
    }

    // ---- self-improvement fixture (synthetic, labelled)
    let (loop_, r) = run_fixture();
    println!("== self-improvement fixture (synthetic workload) ==");
    println!(
        "taught {} verified records; injected bad rejected {}/3",
        r.taught, r.rejected_injected
    );
    println!(
        "workload {} queries: baseline expert wakes {} -> after learning {} ({:.1}% reduction)",
        r.workload, r.baseline_expert_wakes, r.expert_wakes_after, r.reduction_pct
    );
    println!(
        "tier hits cache={} ngram={} hdc={}; correct={} wrong={}",
        r.cache_hits, r.ngram_hits, r.hdc_hits, r.correct_tier_answers, r.wrong_tier_answers
    );
    println!(
        "learner resident ~{} B; JSONL rows {} refusal-audit bad rows {}",
        r.learner_bytes, r.jsonl_rows, r.jsonl_refusal_rows
    );
    for line in loop_.panel_lines() {
        println!("{line}");
    }
    // Write + audit the distillation dataset this run created.
    let path = std::env::temp_dir().join("keimkern-distillation-fixture.jsonl");
    let _ = std::fs::remove_file(&path);
    let bytes = loop_.append_jsonl(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let (rows, bad, hits) = refusal_audit_jsonl(&text);
    println!(
        "distillation JSONL {} ({} bytes): rows={} refusal_rows={} refusal_hits={}",
        path.display(),
        bytes,
        rows,
        bad,
        hits
    );
    assert_eq!(bad, 0);

    // ---- tool sandbox + ledger + MCP
    println!("\n== tool sandbox + MCP ==");
    let sandbox = ToolSandbox::new_temp(SandboxConfig::default()).unwrap();
    println!("namespace available: {}", sandbox.namespace_available());
    let mut client = McpToolClient::new(McpToolServer::new(sandbox));
    client.initialize().unwrap();
    println!("tools: {:?}", client.list_tools().unwrap());
    let call = |client: &mut McpToolClient, name: &str, args: &str| {
        let result = client.call_tool(name, parse_json(args).unwrap()).unwrap();
        let structured = result
            .get("structuredContent")
            .map(|s| s.to_string_compact())
            .unwrap_or_default();
        println!(
            "{name} isError={} {structured}",
            result.get("isError") == Some(&Json::Bool(true))
        );
        result
    };
    call(
        &mut client,
        "sandbox_write",
        r#"{"path":"note.txt","contents":"jail note"}"#,
    );
    call(
        &mut client,
        "sandbox_exec",
        r#"{"argv":["cat","note.txt"]}"#,
    );
    call(&mut client, "sandbox_exec", r#"{"argv":["pwd"]}"#);
    call(
        &mut client,
        "sandbox_exec",
        r#"{"argv":["cat","/etc/passwd"]}"#,
    );
    call(
        &mut client,
        "sandbox_exec",
        r#"{"argv":["curl","https://example.com"]}"#,
    );
    call(&mut client, "ledger_status", "{}");
    for line in client.server_mut().sandbox.panel_lines() {
        println!("{line}");
    }
}
