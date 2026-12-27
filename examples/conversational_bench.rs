//! Conversational pseudo-AI bench: multi-turn scripts through
//! ConversationalCascade vs always-expert. Measures coverage
//! (resolved without generation), correctness on expected
//! substrings, expert wakes, resident bytes, latency.
//! Run: rustc -O --edition 2021 examples/conversational_bench.rs
//!        -o /tmp/conversational_bench && /tmp/conversational_bench
#[path = "../src/conversational.rs"]
mod conversational;
use conversational::*;
use std::time::Instant;

fn main() {
    // (turn, expected substring or "ESCALATE")
    let script: &[(&str, &str)] = &[
        ("hello there", "Hello|Hey"),
        ("my name is Test User", "Test User"),
        ("how are you doing today", "doing well"),
        ("who are you?", "Orion-Synthexis"),
        ("what can you do?", "escalate"),
        ("what is my name?", "Test User"),
        ("remind me to review the draft", "When"),
        ("tomorrow at 9", "review the draft"),
        ("schedule a meeting with the project team tomorrow", "project team"),
        ("thank you so much", "Test User"),
        ("what were we talking about?", "talking about"),
        ("back to coding", "coding"),
        ("do it", "sure"),
        ("say that again", "sure"),
        ("what do you mean?", "clarify"),
        ("i feel so sad and lonely", "sorry|hard"),
        ("i am very happy today", "Glad|Love"),
        ("continue: thank you very", "much"),
        ("paraphrase: I need help with the big file", "require"),
        ("summarize: Local knowledge packs stay on disk. The router selects a backend when needed. Disk storage is inexpensive. The local responder handles covered tasks.", "packs"),
        ("context: The sample project was built by Example Maintainer in 2026 and shipped with 42 demo files.", "Context noted"),
        ("who built the sample project?", "Example Maintainer"),
        ("how many demo files?", "42"),
        ("when did it ship?", "2026"),
        ("goodbye see you later", "Test User"),
        // open-ended: must escalate, never fake it
        ("write an essay about the ocean", "ESCALATE"),
        ("prove the riemann hypothesis", "ESCALATE"),
        ("design a novel distributed consensus protocol", "ESCALATE"),
        ("explain the causes of the french revolution in depth", "ESCALATE"),
        ("write a poem about entropy and loss", "ESCALATE"),
    ];
    let mut engine = ConversationalEngine::default();
    engine.retrieval.learn_verified("what is the capital of france", "Paris.");
    let resident = engine.resident_bytes();
    let mut cascade = ConversationalCascade::new(engine,
        |q: &str| (format!("expert answer to: {}", q), 0.95));

    // Pass 1: script. Pass 2: same script (state warm, forms refill).
    for pass in 1..=2 {
        let start = Instant::now();
        let (mut correct, mut answered) = (0usize, 0usize);
        let wakes_before = cascade.expert_wakes;
        for (turn, expect) in script {
            let (text, tier, _conf) = cascade.ask(turn);
            if *expect == "ESCALATE" {
                if tier == "orion-synthexis" { correct += 1; }
            } else {
                answered += 1;
                if tier == "conversational" && expect.split('|').any(|e| text.contains(e)) {
                    correct += 1;
                } else {
                    println!("  MISS pass{} {:?} -> [{}] {:?} (want {:?})",
                        pass, turn, tier, text, expect);
                }
            }
        }
        let wakes = cascade.expert_wakes - wakes_before;
        println!("pass {}: {}/{} correct, conversational coverage \
                  {:.1}%, expert wakes {} (always-expert would be {}), \
                  {:.1} us/turn",
            pass, correct, script.len(),
            100.0 * (script.len() - wakes) as f32 / script.len() as f32,
            wakes, script.len(),
            start.elapsed().as_micros() as f64 / script.len() as f64);
        let _ = answered;
    }
    // Retrieval-dialogue spot check (verified history)
    let (text, tier, _) = cascade.ask("capital of france?");
    println!("retrieval: [{}] {}", tier, text);
    println!("resident bytes (engine, pre-script): {}", resident);
    for line in cascade.engine.panel_lines() { println!("{}", line); }
}
