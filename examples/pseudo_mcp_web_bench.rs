//! Held-out bench: pseudo-AI tool/MCP/web intelligence.
//! Servers/tools/queries here do not appear in pseudo_tools tests.
//! Run: rustc --edition 2021 -O examples/pseudo_mcp_web_bench.rs -o /tmp/b && /tmp/b

#[path = "../src/pseudo_tools.rs"]
mod pseudo_tools;
use pseudo_tools::*;

const WEATHER: &str = r#"{"result":{"tools":[
  {"name":"get_forecast","description":"Weather forecast for a city",
   "inputSchema":{"type":"object","properties":{
     "city":{"type":"string"},"days":{"type":"integer"}},
    "required":["city"]},"annotations":{"readOnlyHint":true}},
  {"name":"get_alerts","description":"Severe weather alerts for a region",
   "inputSchema":{"type":"object","properties":{
     "region":{"type":"string"}},"required":["region"]},
   "annotations":{"readOnlyHint":true}}]}}"#;
const CALENDAR: &str = r#"{"result":{"tools":[
  {"name":"list_events","description":"List calendar events on a date",
   "inputSchema":{"type":"object","properties":{
     "date":{"type":"string","format":"date"}},
    "required":["date"]},"annotations":{"readOnlyHint":true}},
  {"name":"create_event","description":"Create a calendar event",
   "inputSchema":{"type":"object","properties":{
     "title":{"type":"string"},"date":{"type":"string","format":"date"},
     "attendees":{"type":"string"}},
    "required":["title","date"]}}]}}"#;
const DB: &str = r#"{"result":{"tools":[
  {"name":"run_query","description":"Run a read-only SQL query",
   "inputSchema":{"type":"object","properties":{
     "sql":{"type":"string"}},"required":["sql"]},
   "annotations":{"readOnlyHint":true}},
  {"name":"list_tables","description":"List database tables",
   "inputSchema":{"type":"object","properties":{}},
   "annotations":{"readOnlyHint":true}}]}}"#;

fn sr(title: &str, url: &str, snippet: &str) -> SearchResult {
    SearchResult { title: title.into(), url: url.into(),
        snippet: snippet.into(), body: String::new() }
}

fn main() {
    let mut cat = McpCatalog::new(true);
    for (server, json) in [("weather", WEATHER), ("calendar", CALENDAR),
        ("db", DB)] {
        cat.register_server(server, json).unwrap();
    }
    // Held-out routing tasks: (query, expected tool or "" = decline)
    let tasks: &[(&str, &str)] = &[
        ("forecast city=Tacoma days=3", "weather__get_forecast"),
        ("alerts region=Washington", "weather__get_alerts"),
        ("events date=2026-12-13", "calendar__list_events"),
        ("tables", "db__list_tables"),
        ("query sql=\"select count(*) from users\"", "db__run_query"),
        ("search for seeded weight reconstruction", "web_search"),
        ("calculate 17 * 25", "calculate"),
        ("write a haiku about autumn leaves", ""),
        ("explain quantum entanglement simply", ""),
    ];
    // Before: builtins-only router (no MCP discovery).
    let before_router = ToolRouter::with_builtins();
    let (mut before_ok, mut after_ok, mut wakes) = (0, 0, 0);
    for (q, expected) in tasks {
        let b = before_router.plan(q);
        let b_tool = b.steps.first().map(|s| s.tool.as_str()).unwrap_or("");
        if b_tool == *expected { before_ok += 1; }
        let a = cat.plan(q);
        let a_tool = a.steps.first().map(|s| s.tool.as_str()).unwrap_or("");
        if a_tool == *expected { after_ok += 1; }
        if a.steps.is_empty() { wakes += 1; }
        println!("{q:?} -> before={b_tool:?} after={a_tool:?} \
            expected={expected:?} ready={}", a.ready());
    }
    // Chain execution through fake transport with verification.
    let plan = cat.plan("forecast city=Tacoma");
    let mut transport = |_: &str| Ok(
        r#"{"result":{"content":[{"type":"text",
        "text":"Tacoma forecast: rain Saturday, high 48 degrees."}]}}"#
        .to_string());
    let outs = cat.execute_plan(&plan, &mut transport).unwrap();
    assert!(outs[0].contains("rain"));
    // Web query planning held-out checks.
    let plans = plan_queries(
        "how do I fix the latest llama.cpp build error?", Some(2026));
    let plan_ok = plans.iter().any(|p| p.purpose == "fresh")
        && plans.iter().any(|p| p.query.contains("repair")
            || p.query.contains("bug"));
    // Credibility + synthesis held-out.
    let results = vec![
        sr("Miracle cure!!!", "http://spam.example.net/x",
           "You won't believe this miracle cure, click here, it works \
            for 100 percent of patients according to nobody at all."),
        sr("Trial results", "https://www.nih.gov/trial",
           "According to researchers, the treatment succeeded for 62 \
            percent of patients in the controlled clinical trial study."),
        sr("Treatment", "https://en.wikipedia.org/wiki/Treatment",
           "The treatment succeeded for 62 percent of patients in the \
            controlled trial, according to the published study summary."),
    ];
    let synth = synthesize_answer("treatment percent patients",
        results, 3, 0.35).unwrap();
    println!("\nrouting before {before_ok}/{} after {after_ok}/{} \
        expert wakes {wakes} (declines only)", tasks.len(), tasks.len());
    println!("query plan ok={plan_ok} variants={plans:?}");
    println!("synthesis confidence={:.2} consensus_domains={} \
        dropped_low_cred={}", synth.confidence, synth.consensus_domains,
        synth.dropped_low_credibility);
    println!("catalog resident bytes={} servers={:?}",
        cat.resident_bytes(), cat.servers);
    assert_eq!(after_ok, tasks.len());
    assert!(plan_ok);
    assert_eq!(synth.consensus_domains, 2);
    assert_eq!(synth.dropped_low_credibility, 1);
    println!("BENCH OK");
}
