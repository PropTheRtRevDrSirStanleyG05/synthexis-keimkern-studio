//! Pseudo-AI adaptive tool-calling + web-summary bench.
//! Workload: tool-intent queries (selection accuracy, slot asks,
//! chains, declines), adaptive re-ranking after failures,
//! retry/fallback execution, and extractive summary quality
//! (dedupe, citations, contradictions, verbatim check).
//! Synthetic/deterministic — mechanism evidence, not traffic forecast.
//! Run: rustc -O --edition 2021 examples/pseudo_tools_bench.rs -o /tmp/ptb && /tmp/ptb
#[path = "../src/pseudo_tools.rs"]
mod pseudo_tools;
use pseudo_tools::*;
use std::time::Instant;

fn sr(title: &str, url: &str, snippet: &str) -> SearchResult {
    SearchResult { title: title.into(), url: url.into(),
        snippet: snippet.into(), body: String::new() }
}

fn main() {
    let start = Instant::now();
    let mut router = ToolRouter::with_builtins();

    // --- tool selection workload: (query, expected tool or "" decline)
    let workload: Vec<(&str, &str)> = vec![
        ("search for rust ownership rules", "web_search"),
        ("look up the latest keimkern release", "web_search"),
        ("fetch https://example.com/docs", "fetch_url"),
        ("weather in Tacoma", "weather"),
        ("calculate 12 * 9 + 3", "calculate"),
        ("read file ~/workspace/notes.md", "read_file"),
        ("send email to=stanley@example.com subject=Hi text=Body", "send_email"),
        ("summarize: seeded weights are generated on demand", "summarize_results"),
        ("write a poem about the moon", ""),
        ("explain quantum gravity deeply", ""),
    ];
    let mut correct = 0;
    let mut expert_wakes = 0;
    for (q, expected) in &workload {
        let plan = router.plan(q);
        let got = plan.steps.first().map(|s| s.tool.as_str()).unwrap_or("");
        if got == *expected { correct += 1; }
        if plan.steps.is_empty() { expert_wakes += 1; }
        println!("plan {:<55} -> {:<18} ready={}", q,
            if got.is_empty() { "(decline)" } else { got }, plan.ready());
    }
    println!("selection: {correct}/{} correct, expert wakes {expert_wakes} \
        (always-expert would be {})", workload.len(), workload.len());

    // --- chain
    let plan = router.plan("search for keimkern seedify and summarize");
    println!("chain: {} steps [{}]", plan.steps.len(),
        plan.steps.iter().map(|s| s.tool.as_str())
            .collect::<Vec<_>>().join(" -> "));

    // --- slot filling
    let mut session = ToolSession::new();
    println!("slot ask: {:?}", session.start(&router, "send email"));
    println!("slot fill bad: {:?}", session.fill(&router, "nope"));
    println!("slot fill to: {:?}", session.fill(&router, "a@b.com"));
    session.fill(&router, "Subject");
    println!("slot ready: {:?}", session.fill(&router, "Body"));

    // --- adaptive re-ranking: web_search fails, bm25 rises for
    // overlapping intent; stats persist as text.
    for _ in 0..8 { router.record("web_search", false); }
    for _ in 0..8 { router.record("bm25_search", true); }
    println!("rank after failures: {:?}", router.rank("search documents"));
    println!("stats:\n{}", router.stats_to_text());
    let mut fresh = ToolRouter::with_builtins();

    // --- execution: transient retry + fallback, $prev chain
    let plan = fresh.plan("search for rust traits and summarize");
    let mut n = 0;
    let out = fresh.execute_plan(&plan, &mut |c: &ToolCall| {
        n += 1;
        match c.tool.as_str() {
            "web_search" if n == 1 => Err("503 temporary".into()),
            "web_search" => Ok("Rust traits define shared behavior \
                across types in programs. [1]".into()),
            "summarize_results" => Ok(format!("summary of: {} [1]",
                c.arg("text").unwrap_or(""))),
            _ => Err("unknown".into()),
        }
    }, ExecPolicy::default()).expect("chain executes");
    println!("exec chain: tool={} attempts={} verified={} backoff={:?}",
        out.tool_used, out.attempts, out.verified, out.backoff_ms);
    for line in &out.log { println!("  {line}"); }

    // --- web summary
    let results = vec![
        sr("KeimKern seeds", "https://example.com/a?utm_source=x",
            "KeimKern seedify reconstructs model weights from seeded \
             basis tiles on demand. Inactive experts use no resident \
             memory in the seeded library design."),
        sr("KeimKern seeds", "https://www.example.com/a/",
            "KeimKern seedify reconstructs model weights from seeded \
             basis tiles on demand."),
        sr("Active cap", "https://example.org/b",
            "The active parameter cap keeps one to two billion \
             parameters active per token during generation. Seeded \
             experts stream from disk when the router selects them."),
        sr("Skeptical take", "https://example.net/c",
            "Inactive experts use resident memory in the seeded \
             library design according to critics of the approach."),
        sr("Numbers", "https://example.net/d",
            "The seeded library holds 122 billion total parameters \
             across all flagship experts combined today."),
        sr("Other numbers", "https://example.net/e",
            "The seeded library holds 13 billion total parameters \
             across all flagship experts combined today."),
    ];
    let s = summarize_results("seeded library inactive experts memory",
        results, 4).expect("summary");
    println!("\nsummary ({} sentences, {} sources, {} dupes dropped, \
        {} contradictions):\n{}", s.sentences, s.sources_used,
        s.duplicates_dropped, s.contradictions.len(), s.text);

    println!("\nrouter resident {} B; bench wall {:?} (contended host)",
        router.resident_bytes(), start.elapsed());
}
