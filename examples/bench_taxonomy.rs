//! Run the error-taxonomy tooling over benchmark receipt JSON files
//! produced by eval/run_reconstructed_public_suites.py.
//! Usage: bench_taxonomy <receipts.json> [previous-receipts.json]
use keimkern_studio::error_taxonomy::{
    analyze, compare, recommendations, BenchRecord, ClassifyConfig,
};

fn records(path: &str) -> Vec<BenchRecord> {
    let text = std::fs::read_to_string(path).expect("read receipts");
    let value: serde_json::Value = serde_json::from_str(&text).expect("parse receipts");
    let mut out = Vec::new();
    for suite in value["results"].as_array().expect("results array") {
        let name = suite["benchmark"].as_str().unwrap_or("unknown");
        if let Some(cases) = suite["cases"].as_array() {
            for case in cases {
                out.push(BenchRecord {
                    suite: name.to_string(),
                    question: case["prompt"].as_str().unwrap_or_default().to_string(),
                    expected: case["gold"].to_string(),
                    predicted: case["predicted_output"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                    correct: case["correct"].as_bool(),
                    latency_ms: case["seconds"].as_f64().map(|s| s * 1000.0),
                    mechanism: case["tier"].as_str().map(str::to_string),
                    timed_out: case["error"]
                        .as_str()
                        .map(|e| e.contains("timed out") || e.contains("timeout"))
                        .unwrap_or(false),
                    error: case["error"].as_str().map(str::to_string),
                });
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = ClassifyConfig::default();
    let current = analyze(&records(&args[1]), &cfg);
    println!("{}", current.to_markdown());
    println!("\n## Recommendations (ranked by failure mass)\n");
    for rec in recommendations(&current) {
        println!(
            "- {}: {} failures ({:.1}% of failures) — {} ({})",
            rec.category.as_str(),
            rec.failures,
            rec.share_of_failures * 100.0,
            rec.mechanism,
            rec.rationale
        );
    }
    if let Some(previous_path) = args.get(2) {
        let previous = analyze(&records(previous_path), &cfg);
        println!("\n{}", compare(&current, &previous).to_markdown());
    }
}
