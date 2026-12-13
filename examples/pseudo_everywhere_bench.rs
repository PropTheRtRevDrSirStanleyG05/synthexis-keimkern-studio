//! Bench: unified attribution across surfaces + gap mechanisms.
//! Run standalone: rustc -O examples/pseudo_everywhere_bench.rs -o /tmp/peb && /tmp/peb
#[path = "../src/pseudo_everywhere.rs"]
mod pseudo_everywhere;
use pseudo_everywhere::*;

fn main() {
    let mut r = TierRegistry::default();
    // Synthetic mixed workload: pseudo answers where mechanism exists,
    // expert wakes only for open-ended generation.
    let pseudo = [
        (Surface::Chat, "symbolic-math"), (Surface::Chat, "smalltalk"),
        (Surface::Code, "sort-imports"), (Surface::Code, "explain-error"),
        (Surface::Tools, "intent-tool-plan"), (Surface::Search, "bm25-summary"),
        (Surface::Memory, "fact-recall"), (Surface::Routing, "cheapest-tier"),
        (Surface::Seedify, "tier-recommend"), (Surface::Training, "dedupe"),
        (Surface::Agents, "checklist"), (Surface::Api, "pseudo-endpoint"),
        (Surface::Gui, "tier-panel"),
    ];
    for (s, m) in pseudo { r.record(&Attribution::pseudo(s, m, 0.95, 4096)); }
    for s in [Surface::Chat, Surface::Code] {
        r.record(&Attribution { surface: s, tier: "orion-synthexis", mechanism: "generated".into(),
            confidence: None, expert_wakes: 1, resident_bytes: 1 << 30, latency_us: 9000 });
    }
    print!("{}", r.markdown());
    println!("{}", r.panel_text());

    let docs: Vec<String> = (0..200).map(|i| format!("doc number {} about topic {}", i % 50, i % 50)).collect();
    let (keep, removed) = dedupe_dataset(&docs, 0.8);
    println!("dedupe: kept {} removed {}", keep.len(), removed);
    println!("seedify flagship Q4: {:?}", seedify_recommend(false, true, "Q4_K_M"));
}
