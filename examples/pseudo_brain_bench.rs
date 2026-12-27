use std::time::Instant;
use keimkern_studio::pseudo_brain::*;

fn main() {
    let mut brain = CentralExecutive::new();
    let queries = [
        "what is 17 * 6", "explain rust borrow checker", "write a poem about the sea",
        "capital of france", "debug this compiler error", "plan a trip",
    ];
    let start = Instant::now();
    let rounds = 200;
    for _ in 0..rounds {
        for q in queries { std::hint::black_box(brain.process(q, false)); }
    }
    let elapsed = start.elapsed();
    let total = rounds * queries.len();
    println!("pseudo-brain: {} decisions in {:?} ({:.1} us/decision)",
        total, elapsed, elapsed.as_micros() as f64 / total as f64);
    println!("resident bytes: {} ({:.1} KiB)", brain.resident_bytes(),
        brain.resident_bytes() as f64 / 1024.0);
    println!("titans updates {} skipped {}", brain.titans.updates, brain.titans.skipped);
    for q in queries { println!("{} => {}", q, brain.process(q, false).attribution); }
}
