use std::time::Instant;
fn main() {
    let queries = [
        "write an essay about tidal energy storage",
        "should we adopt a four day week?",
        "write a story about a clockmaker",
        "write a function that computes fibonacci in rust",
    ];
    let start = Instant::now();
    let rounds = 250;
    let mut bytes = 0usize;
    for _ in 0..rounds {
        for q in queries {
            let (t, _, _) = keimkern_studio::pseudo_longform::answer(q, &[]).unwrap();
            bytes += t.len();
        }
    }
    let total = rounds * queries.len();
    println!("pseudo-longform: {} compositions in {:?} ({:.1} us/composition, avg {} chars)",
        total, start.elapsed(), start.elapsed().as_micros() as f64 / total as f64, bytes / total);
    println!("resident bytes: {}", keimkern_studio::pseudo_longform::resident_bytes());
}
